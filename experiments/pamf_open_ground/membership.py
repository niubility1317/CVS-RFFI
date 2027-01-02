"""L-only channel-ordered virtual identities with paired registration decisions."""
import numpy as np
import torch
from torch.nn import functional as F

from . import virtual
from .source import require, simulate
from .worker import SCENES, array

DRAW = 2026125059
CHANNEL = 2026125159
N = 1728
ENROLLED = 72
PLANS = {"post0":[0,0,0,0],"pre0":[1,0,0,0],"pre18":[1,0.018,0,0],"pre54":[1,0.054,0,0],"pre162":[1,0.162,0,0],"bound54":[1,0.054,0.054,0],"bound18":[1,0.018,0.018,0],"flipPre":[1,0.054,0,1]}
COLUMNS = ['member_rank', 'member_gate', 'member_ordered', 'member_A', 'member_R',
           'member_switch', 'member_weighted']


# Apply to the same-scene measured task only. The role loss still sees its own references.
GUARDS = {"pOwn54":["pre162",0.054,0],"pBoth54":["pre162",0.054,0.054],"pBoth162":["pre162",0.162,0.162],"pBoth486":["pre162",0.486,0.486],"bOwn54":["bound54",0.054,0],"bBoth54":["bound54",0.054,0.054],"bBoth162":["bound54",0.162,0.162],"bBoth486":["bound54",0.486,0.486]}
GUARD_COLUMNS = ['scene_shortfall', 'scene_overlap', 'scene_unique', 'scene_eligible', 'scene_cost']


def scene_guard(z, tau, weights, clean_support):
    if clean_support:
        return z.new_zeros(()), z.new_zeros(len(GUARD_COLUMNS))
    from .boundary import scores
    own, rival = scores(z[:48])
    correct = own > rival
    # Normalize by all eighteen queries. Do not move the threshold in response to V.
    low = (80 * F.relu(tau + .002 - own) * correct).mean()
    high = (80 * F.relu(rival - tau + .002)).mean()
    value = weights[0] * low + weights[1] * high
    good = ((own >= tau) & (rival < tau)).float().mean()
    stats = torch.stack([low, high, good, correct.float().mean(), value]).detach()
    return value, stats


def make_draws():
    rng = np.random.default_rng(DRAW)
    # Five support donors and six query donors sampled without replacement per identity/cell.
    return np.stack([rng.choice(420, 11, replace=False)
                     for _ in range(15 * N)]).reshape(15, N, 11)


class Bank:
    rotation = None

    def __init__(self, source, original, mask, weights, empirical_plan=None, pairing_plan=None, mixed_support=False, stable_fraction=0, role_plan=None, screen=None, screen_tau=None, same_scene=False, repeat_plan=None, twenty_plan=None, staged=False, blind=None):
        x, order, rx, day, ids = source
        require(len(x) == len(ids) == 6300 and order.shape == (15, 6, 70)
                and original.delta.shape == (15, N, 256)
                and original.ids.shape == (5550, 432) and weights in PLANS.values(),
                'Expected the paired L bank')
        before, rank, gate, flip = weights
        self.enabled = bool(rank or gate)
        self.plan, self.ids, self.mask = original.plan, original.ids, mask
        device = self.ids.device
        def put(t):
            return torch.utils.dlpack.from_dlpack(np.ascontiguousarray(t)).to(device)
        clean = put(x[order.ravel()]).reshape(15, 6, 70, 2, 256)
        obs = virtual.normalize(torch.complex(clean[..., 0, :], clean[..., 1, :]))
        cell = obs.mean(2)
        center = cell.mean(1, keepdim=True)
        parent = torch.arange(N, device=device) % 6
        mean = center + .75 * (cell[:, parent] - center)
        full = mean + original.delta
        self.paired_index = None
        draws = make_draws()
        if screen is not None:
            require(before and self.enabled and empirical_plan is None and pairing_plan is None
                    and not stable_fraction and role_plan is not None and screen_tau is not None,
                    'Expected screened pOwn54 enrollment')
            full,statistics = screen.build(obs,original.delta,draws,screen_tau)
            original.info.update(statistics)
        elif role_plan is not None:
            from .counterfactual import generate
            require(before and self.enabled and empirical_plan is None and pairing_plan is None
                    and not stable_fraction, 'Unexpected alternate virtual generator')
            full, statistics = generate(cell,self.ids,role_plan)
            original.info.update(statistics)
        elif stable_fraction:
            from .brepel_pown import stable_profiles
            require(before and self.enabled and empirical_plan is None and pairing_plan is None,
                    'Stable identities require the pOwn54 pre-channel task')
            full, statistics = stable_profiles(obs, original.delta, stable_fraction, self.ids)
            original.info.update(statistics)
        elif pairing_plan is not None:
            from . import measured_pairs
            require(before and self.enabled and empirical_plan is not None and
                    pairing_plan[1]==empirical_plan[0], 'Incorrect paired radio configuration')
            full,self.paired_index,statistics = measured_pairs.make(cell, original.delta, self.ids, pairing_plan)
            original.info.update(statistics)
        elif empirical_plan is not None:
            from . import empirical
            require(before and self.enabled and empirical_plan in empirical.PLANS.values(),
                    'Measured contrast requires pre-channel membership')
            full, statistics = empirical.profiles(cell, original.delta, empirical_plan[0])
            original.info.update(statistics)
        residual = (obs - cell[:, :, None]).flatten(1, 2)
        custom=None
        if blind is not None:
            require(staged and screen is not None and before and self.enabled and twenty_plan is not None
                    and not mixed_support and not same_scene and repeat_plan is None, 'Only on the fixed staged task')
            custom,record=blind.make(draws,cell)
            original.info.update(record)
        self.support = None
        self.queries = torch.empty(6, 15, N, 2, 256, device=device)
        def packets(z):
            return torch.stack((z.real, z.imag), dim=-2)
        d = torch.arange(15, device=device)[:, None]
        if self.enabled:
            noise = residual[d[:, :, None], put(draws[:, :, :5])] if custom is None else custom[:,:,:5]
            self.support = packets(virtual.normalize(full[:, :, None] + noise))
        self.same_scene=None
        if same_scene:
            from .matched_switch import support_bank
            require(self.enabled and screen is not None and not mixed_support and before,
                    'Expected the original screened enrollment task')
            self.same_scene=support_bank(self.support,source,draws,CHANNEL)
            original.info.update(same_support_pool=6*15*N*5,
                                 same_support_visits=360*(5550-int(mask.sum())))
        self.mixed=None
        if mixed_support:
            from .support_channels import virtual_support
            self.mixed=virtual_support(self.support,source,draws[:,:,:5],CHANNEL)
            print('MIXED_SUPPORT_READY',tuple(self.mixed.shape),flush=True)
        for s, sc in enumerate(SCENES[1:]):
            donors = draws[:, :, s + 5]
            noise = residual[d, put(donors)] if custom is None else custom[:,:,s+5]
            base = (full if before else mean) + noise
            iq = array(packets(virtual.normalize(base))).reshape(-1, 2, 256)
            who = np.take_along_axis(order.reshape(15, 420), donors, axis=1).ravel()
            keys = [f'{ids[k]}:virtual:{j % N}' for j, k in enumerate(who)]
            y = simulate(iq, range(len(who)), rx[who], day[who], keys, sc, training_seed=CHANNEL)
            y = put(y).reshape(15, N, 2, 256)
            z = virtual.normalize(torch.complex(y[..., 0, :], y[..., 1, :]))
            if not before:
                z = virtual.normalize(z + original.delta)
            self.queries[s].copy_(packets(z))
            print('MEMBERSHIP_POOL', sc, len(who), flush=True)
        exposures = array(self.ids)
        groups = np.asarray([s * 15 + b for s, a, b, *_ in self.plan])
        keys = groups[:, None] * N + exposures
        counts = np.bincount(exposures[:, :ENROLLED].ravel(), minlength=N)
        require(counts.min() > 0 and bool(torch.isfinite(self.queries).all()), 'Missing training profiles')
        self.info = dict(original.info, kind='L_before' if before else 'L_after',
                         unique_recipes=int(np.unique(keys).size), donor_seed=DRAW,
                         channel_seed=CHANNEL, residual_records=6300, query_pool=6 * 15 * N,
                         registered_virtual_support=5550 * ENROLLED * 5 * self.enabled,
                         registered_virtual_queries=5550 * ENROLLED * self.enabled,
                         registered_profiles=N * self.enabled,
                         minimum_enrollments=int(counts.min()) * self.enabled,
                         maximum_enrollments=int(counts.max()) * self.enabled,
                         mixed_steps=int(mask.sum()) * self.enabled, sibling_flip=flip)

        if twenty_plan is not None:
            from .twenty_ground import Enrollment
            require(self.enabled and before and screen is not None and not mixed_support
                    and not same_scene and repeat_plan is None,'Independent ground K20 supports required')
            self.twenty=Enrollment(self,source,full,residual,draws,twenty_plan,staged,custom)
        if repeat_plan is not None:
            from .repeat_views import build
            require(self.enabled and before and not mixed_support and not same_scene and screen is not None,
                    'Expected only the original screened enrollment and clean virtual supports')
            self.rotation=build(self,source,full,residual,draws,repeat_plan,CHANNEL)

    def batch(self, i):
        if self.rotation is not None:
            from .repeat_views import batch
            return batch(self,i)
        scene, a, b, *_ = self.plan[i]
        ids = self.ids[i]
        q = self.queries[scene, b, ids]
        if not self.enabled:
            return q
        refs=self.support if self.mixed is None or self.mask[i] else self.mixed
        if self.same_scene is not None and not self.mask[i]:
            refs=self.same_scene[scene]
        support = refs[a, ids[:ENROLLED]].reshape(-1, 2, 256)
        return torch.cat((q, support))


def task(probe, own, replacement, distractors, tau):
    score = (probe * own).sum(-1)
    alt = (probe * replacement).sum(-1)
    sim = probe @ distractors.transpose(1, 2)
    rival = sim.masked_fill(torch.eye(6, dtype=torch.bool, device=sim.device), -torch.inf).amax(-1)
    absent = torch.maximum(rival, alt)
    rank = F.softplus(80 * (absent - score + .01)).mean()
    gate = .5 * (F.softplus(80 * (tau - score)).mean() + F.softplus(80 * (absent - tau)).mean())
    accepted = (score >= tau) & (score > rival)
    rejected = absent < tau
    return torch.stack([rank, gate, (score > absent).float().mean(), accepted.float().mean(),
                        rejected.float().mean(), (accepted & rejected).float().mean()])


def objective(z, tau, weights, mixed, pairs=None):
    _, rank, gate, flip = weights
    if not (rank or gate):
        require(z.shape == (522, 160), 'Wrong order-control shape')
        return z.new_zeros(()), z.new_zeros(len(COLUMNS))
    require(z.shape == (882, 160), 'Wrong registration shape')
    h = F.normalize(z, dim=1)
    probe = h[90:90+ENROLLED].reshape(12, 6, 160)
    center = F.normalize(h[522:].reshape(12, 6, 5, 160).mean(2), dim=-1)
    if flip:
        # Fixed queries, other five references and support set. Relabel sibling pairs only.
        probe = probe.reshape(6, 2, 6, 160).flip(1).reshape(12, 6, 160)
    from .measured_pairs import replacement
    alternate = replacement(center, pairs)
    values = [task(probe, center, alternate, center, tau)]
    if mixed:
        # Both types of gallery are clean here. Use both complementary choices per family.
        real = F.normalize(h[:30].reshape(6, 5, 160).mean(1), dim=-1)[None].expand(12, -1, -1)
        real_q = h[30:48].reshape(6, 3, 160).transpose(0, 1).repeat(4, 1, 1)
        k = torch.arange(6, device=z.device)
        mask = ((torch.arange(12, device=z.device)[:, None] + k) % 6 < 3)[..., None]
        for side in (mask, ~mask):
            other = torch.where(side, real, center)
            values.extend((task(probe, center, real, other, tau), task(real_q, real, center, other, tau)))
    detail = torch.stack(values).mean(0)
    loss = rank * detail[0] + gate * detail[1]
    return loss, torch.cat([detail.detach(), loss.detach().reshape(1)])


def validation(source, ids):
    from .channel_order import as_iq, make_base
    x, order, rx, day = source
    require(len(x) == len(ids) == 27000 and order.shape == (15, 6, 300), 'V only')
    ix = order[:, :, 20:110]
    batch = torch.utils.dlpack.from_dlpack(np.ascontiguousarray(x[ix])).cuda()
    who, full, _, _ = make_base(batch, ix)
    clean = as_iq(virtual.normalize(full))
    values = [clean]
    for sc in SCENES[1:]:
        iq = simulate(clean, range(len(who)), rx[who], day[who], [ids[i] for i in who], sc)
        t = torch.utils.dlpack.from_dlpack(iq).cuda().reshape(15, 90, 6, 2, 256)
        values.append(as_iq(virtual.normalize(torch.complex(t[..., 0, :], t[..., 1, :]))))
    return np.concatenate(values)


def score(row, out, physical, tau, *, field='open', path=None):
    from .gallery_audit import score_one
    from tools.pamf_registration_toggle import panel, unit
    v = np.load(out / 'member_proxy.npy' if path is None else path, allow_pickle=False)
    result = score_one(row, out, field, v, tau, physical)
    switches = []
    for i, sc in enumerate(SCENES):
        n = 20 if i else 300
        with np.load(out / (sc + '.npz'), allow_pickle=False) as z:
            real = unit(z[field].reshape(15, 6, n, 160)[:, :, :20])
        virtual_q = unit(v[i])
        if i == 0:
            clean = real, virtual_q
        for ref in (['same'] if not i else ['clean', 'same']):
            support = clean if ref == 'clean' else (real, virtual_q)
            for role, other, values in panel(real, virtual_q, *support, tau):
                if other == 'mixed':
                    switches.append(dict(method=row, query=role, scene=sc, reference=ref, **values))
    return dict(row=row, results=result, switches=switches)
