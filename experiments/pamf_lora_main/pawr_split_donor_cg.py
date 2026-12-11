"""Test real-gain directional observation precision in the frozen DURA solve."""

import argparse
from pathlib import Path
import time

import torch
from torch import nn
from torch.nn import functional as F

from . import pawr_split_donor_dose_profile as profile
from . import packet_same_domain_dual as native_paths


fusion = profile.fusion
adoption, fixed, study, prior, compact, dual, eq = (
    profile.adoption, profile.fixed, profile.study, profile.prior, profile.compact, profile.dual, profile.eq
)
group, raw, cross = fusion.group, fusion.raw, fusion.cross
SEED, STEPS = 2026121579, 2200
SIZES = (1200, 360, 450, 450)
DOSE, RATES = fusion.DOSE, fusion.RATES
ACTIONS = ("prior_rank", "native_update", "receive_metric", "rolled_gain_metric",
           "gain_emphasis", "gain_discount", "gain_consistency")
LEARNABLE = (0, 1, 2, 4, 5, 6)
MODES = ("balanced_rank", "harm_priority_rank")
STRENGTH = .65
EXTRAS = 5


def project(v, template, width):
    v = v.unflatten(1, (-1, width))
    t = template.unflatten(1, (-1, width))
    squared = eq.power(t)
    coefficient = (v * t.conj()).real.mean(-1) / squared.clamp_min(1e-12)
    return (coefficient[..., None] * t).flatten(1)


def solve_metric(action, proposal, current, variance, residual, adjoint_residual, template, shift, width):
    """Take the same two CG updates with a fixed real SPD observation metric."""
    from experiments.pamf_action_restore.models import SCALE
    from experiments.pamf_action_restore.operators import real_dot

    precision = variance[:, None].reciprocal()
    delta = current - proposal
    shift = shift.repeat_interleave(width, dim=-1)
    r = precision * adjoint_residual - delta / (SCALE ** 2)
    r = r + action.adjoint(precision * shift * project(residual, template, width))
    direction = r
    dot = real_dot(r, r)
    for step in range(2):
        v = action(direction)
        applied = action.adjoint(precision * (v + shift * project(v, template, width))) + direction / (SCALE ** 2)
        alpha = dot / real_dot(direction, applied).clamp_min(1e-20)
        delta = delta + alpha[:, None] * direction
        if step == 0:
            r = r - alpha[:, None] * applied
            following = real_dot(r, r)
            direction = r + (following / dot.clamp_min(1e-20))[:, None] * direction
            dot = following
    return proposal + delta


@torch.no_grad()
def geometry(paths, y, width, verify=False):
    from experiments.pamf_r46_cuda_graph.program import estimate
    from experiments.pamf_r65_inference.program import reused_map

    net = native_paths.net
    tracked = hasattr(paths.gain, "tracker") and y.shape[-1] == 8192
    if tracked:
        g_mid, g, (observed, rotation, scale) = native_paths.lora_gain(paths.gain, y)
        gain_edit = (g - g_mid).reshape_as(observed) * rotation.conj() / scale
        map_back = lambda v: (v.reshape_as(observed) * rotation * scale).reshape_as(y)
    else:
        g_mid, g = paths.generic_gain(y)
        observed, gain_edit = y, g - g_mid
        map_back = lambda v: v.reshape_as(y)

    x, donor = observed.reshape(-1, 256), gain_edit.reshape(-1, 256)
    packet = net.pair(x)
    coarse = paths.dura.frozen.coarse(packet)
    action, variance = estimate(paths.dura.frozen.estimator, packet, coarse)
    current = net.complex_iq(coarse)
    logvar = (variance.log().clamp(-16, 4) / 8)[:, None, None].expand(-1, 1, x.shape[-1])
    for index, prior_net in enumerate(paths.dura.prior):
        last = current
        residual = x - action(last)
        adj = action.adjoint(residual)
        white = net.pair(adj)
        white = white / (white.square().mean((1, 2), keepdim=True) + 1e-6).sqrt()
        proposal = net.complex_iq(coarse + net.SCALE * prior_net(
            torch.cat((packet, coarse, net.pair(last), white, logvar), 1)))
        current = reused_map(action, proposal, last, variance[:, None], adj)
        if index == 0:
            first = current

    evidence = action(donor)
    r = residual.unflatten(1, (-1, width))
    d = evidence.unflatten(1, (-1, width))
    similarity = F.cosine_similarity(torch.view_as_real(r).flatten(-2),
                                     torch.view_as_real(d).flatten(-2), dim=-1, eps=1e-8)
    neighbor = F.avg_pool1d(similarity[:, None], 3, stride=1, padding=1, count_include_pad=False).squeeze(1)
    trust = (similarity + neighbor) * .5
    one = torch.ones_like(trust)
    rolled = d.roll(width // 4, dims=-1).flatten(1)
    arms = ((residual, one), (rolled, one), (evidence, one), (evidence, -one), (evidence, trust))
    # Subtract a nominal solve done with the identical arithmetic. Only the metric changes.
    nominal = solve_metric(action, proposal, last, variance, residual, adj, evidence, one * 0., width)
    updates = [map_back(current - last)]
    for template, odds in arms:
        revised = solve_metric(action, proposal, last, variance, residual, adj, template, STRENGTH * odds, width)
        updates.append(map_back(revised - nominal))

    endpoint = y + map_back(current - x) if tracked else map_back(current)
    middle = y + map_back(first - x) if tracked else map_back(first)
    end = torch.stack((endpoint, g), 1)
    mid = torch.stack((middle, g_mid), 1)
    if verify:
        base_end, base_mid = paths(y)
        torch.testing.assert_close(end, base_end, rtol=3e-5, atol=4e-6)
        torch.testing.assert_close(mid, base_mid, rtol=3e-5, atol=4e-6)
        torch.testing.assert_close(nominal, current, rtol=3e-5, atol=4e-6)
        zero = solve_metric(action, proposal, last, variance, residual, adj, evidence * 0., one, width)
        torch.testing.assert_close(zero, nominal, rtol=0., atol=0.)
        left, right = action(x), action(donor)
        metric = lambda z: z - STRENGTH * project(z, evidence, width)
        adjoint_left = (left.conj() * metric(right)).real.sum(-1)
        adjoint_right = (metric(left).conj() * right).real.sum(-1)
        torch.testing.assert_close(adjoint_left, adjoint_right, rtol=2e-4, atol=1e-5)
        if ((left.conj() * metric(left)).real.sum(-1) < (1.-STRENGTH-1e-5)*left.abs().square().sum(-1)).any():
            raise ValueError("Observation metric violated its positive lower bound")

    signal = eq.power(x.unflatten(1, (-1, width))).sqrt().clamp_min(1e-7)
    local = torch.stack((similarity, neighbor, eq.power(d).sqrt()/signal, eq.power(r).sqrt()/signal, trust), -1)
    return end, mid, torch.stack(updates, 1), local.reshape(len(y), -1, EXTRAS)


@torch.no_grad()
def observe(y, paths, parent, direction, rank, old_cut, verify=False):
    width = 32 if y.shape[-1] == 256 else 128
    end, mid, solver, evidence = geometry(paths, y, width, verify=verify)
    anchor = study.parent_index(y, end, mid, parent)
    ref, pool, support, norm = fusion.oracle.clean.basis_pool(y, end, mid, anchor)
    info = group.features(y, end, mid, anchor, ref, pool, support, norm)
    z, embedding = direction(raw.observation(y, end, mid, anchor, ref, pool, support, norm, info)[-1])
    context = torch.cat((info.mean(1), embedding), 1)
    grad = z.clamp(-7., 7.).sinh() * group.SCALE
    old, feat, old_support = fixed.waves(y, ref, pool, support, norm, grad)
    value = fixed.utility(rank(feat.masked_fill(~old_support[:,None,:,None], 0.).half().float(),
                               context, old_support), protect=True)
    score, action = value.max(1)
    i = torch.arange(len(y), device=y.device)
    winner = old[i, action]
    previous = torch.where(((score > old_cut) & old_support.any(1))[:, None], winner, ref)
    # Include all existing protected-rank actions and the physical donor as oracle competitors.
    legacy, legacy_support, h, error, drift, _ = fusion.directions(y, ref, pool, support, norm, grad)
    existing = torch.cat((old, legacy[:, fusion.PHYSICAL:fusion.PHYSICAL+1]), 1)
    windowed = ref.unflatten(1, (-1, width))
    solver = solver.unflatten(-1, (-1, width))
    level = eq.power(y).sqrt().clamp_min(1e-7)
    proposals = DOSE * eq.unit_direction(solver) * norm[:, None, :, None]
    active_solver = (eq.power(solver).sqrt() > 1e-7 * level[:, None, None]).all(1)
    cap = (proposals.abs() <= eq.AMP_CAP * windowed[:,None].abs() + 1e-8).all(-1).all(1)
    common = old_support & legacy_support & active_solver & cap
    mask = common.repeat_interleave(width, dim=1)
    waves = torch.cat((winner[:,None], (windowed[:,None] + proposals).flatten(-2)), 1)
    waves = torch.where(mask[:,None], waves, ref[:,None])
    existing = torch.where(mask[:,None], existing, ref[:,None])
    expected = DOSE * norm[:,None] * common[:,None]
    actual = eq.power((waves-ref[:,None]).unflatten(-1, (-1, width))).sqrt()
    if ((actual-expected).abs()/level[:,None,None]).amax() > 1e-6 or not bool(waves.isfinite().all()):
        raise ValueError("CG candidate did not preserve exact local RMS on the common support")
    x = cross.describe(y, waves, ref, end[i, 1-anchor], h, error, drift, width)
    x = torch.cat((x, evidence[:,None].expand(-1, len(ACTIONS), -1, -1)), -1)
    x = x.clamp(-32., 32.).masked_fill(~common[:,None,:,None], 0.).half()
    distance = eq.power(waves - waves[:, 1:2]).sqrt() / level[:, None]
    return end, ref, waves, existing, previous, context, x, common, score, old_support.sum(1), distance


class Rank(nn.Module):
    def __init__(self):
        super().__init__()
        dim = cross.FEATURES + cross.PHYSICAL + EXTRAS
        self.window = nn.Sequential(nn.LayerNorm(dim*2), nn.Linear(dim*2, 64), nn.SiLU(), nn.Linear(64, 48))
        self.context = nn.Sequential(nn.LayerNorm(group.FEATURES+128), nn.Linear(group.FEATURES+128, 64), nn.SiLU())
        self.readout = nn.Sequential(nn.LayerNorm(160), nn.Linear(160, 80), nn.SiLU(), nn.Linear(80, 4))

    def forward(self, x, context, support):
        f = self.window(torch.cat((x, x - x[:, :1]), -1))
        mask = support[:,None,:,None]
        mean = (f * mask).sum(2) / support.sum(1).clamp_min(1)[:,None,None]
        high = f.masked_fill(~mask, -100.).amax(2).clamp_min(-32.)
        ctx = self.context(context)[:,None].expand(-1, x.shape[1], -1)
        return self.readout(torch.cat((mean, high, ctx), -1))


def utility(z, mode):
    harm, _, repair = (z[..., :3] - z.new_tensor((3., 1., 3.)).log()).softmax(-1).unbind(-1)
    return repair - (2.75 if mode == MODES[1] else 1.) * harm + .12*z[...,3]


def fit(panes, side, mode):
    x, context, support, _, _, hit, margin, _ = (torch.cat(v) for v in zip(*panes, strict=True))
    candidates = hit[:,1:1+len(ACTIONS)][:, LEARNABLE]
    event = candidates.long() - hit[:, :1].long()
    delta = ((margin[:,1:1+len(ACTIONS)][:,LEARNABLE] - margin[:,:1]) / .22).asinh()
    valid = torch.where(support.any(1))[0]
    rare = torch.where(support.any(1) & (event != event[:,:1]).any(1))[0]
    if not len(valid):
        raise ValueError("No common source-U support for ranking CG candidates")
    torch.manual_seed(SEED)
    rng = torch.Generator().manual_seed(SEED)
    model = Rank().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=.00045, weight_decay=.005)
    for step in range(1, STEPS+1):
        i = valid[torch.randint(len(valid), (64,), generator=rng)]
        w = torch.ones(64, device="cuda")
        if len(rare):
            i = torch.cat((i, rare[torch.randint(len(rare), (16,), generator=rng)]))
            informative = (event[i] != event[i,:1]).any(1).float().cuda()
            w = (.8 + .2 * len(valid)/len(rare) * informative).reciprocal()
        opt.zero_grad(set_to_none=True)
        z = model(x[i].float().cuda(), context[i].cuda(), support[i].cuda())[:,LEARNABLE]
        change = event[i].cuda()
        ce = F.cross_entropy(z[...,:3].transpose(1,2), change+1, weight=z.new_tensor((3.,1.,3.)), reduction="none")
        calibration = F.smooth_l1_loss(z[...,3], delta[i].cuda(), reduction="none")
        value = utility(z, mode)
        better = change[:,:,None] > change[:,None,:]
        cost = 1. + (1.75 if mode == MODES[1] else 0.) * (change[:, None, :] < 0)
        pair = (cost * better * F.softplus(.10 + value[:,None,:] - value[:,:,None])).sum((1,2))
        pair = pair / better.sum((1,2)).clamp_min(1)
        loss = ((ce.mean(1) + .6*calibration.mean(1) + .45*pair) * w).sum() / w.sum()
        loss.backward()
        opt.step()
        if step in (1, 700, 1500, STEPS):
            print("PAWR_DONOR_CG_FIT", side, mode, step, float(loss.detach()), flush=True)
    return model.eval().requires_grad_(False)


@torch.no_grad()
def cache(project, side, paths, parent, direction, rank, reader, bank, rows, batch, kind):
    old_cut = cross.previous.cutoff(project, side)
    if kind != "cal":
        target = torch.cat([reader(v.cuda()) for v in bank["clean"][rows.tolist()].split(batch)]).argmax(1)
    if kind == "held":
        pawr, amp, dose, limit = compact.teacher(project, side)
    panels = []
    for scene, packets in enumerate(prior.prev.source_views(project, side, bank, rows)):
        pieces = []
        for j in range(0, len(packets), batch):
            y = packets[j:j+batch].cuda()
            end, ref, waves, old, previous, ctx, x, support, score, old_count, distance = observe(
                y, paths, parent, direction, rank, old_cut)
            hit = torch.empty((len(y),0), device=y.device, dtype=torch.bool)
            margin = torch.empty((len(y),0), device=y.device)
            if kind != "cal":
                inputs = torch.cat((ref[:,None], waves), 1)
                if kind == "held":
                    native = end[:,0 if side == "wisig" else 1]
                    controls = torch.stack((native, compact.forward(pawr,amp,dose,limit,y), previous), 1)
                    inputs = torch.cat((inputs, old, controls), 1)
                logits = study.classified(reader, inputs, batch, dual.identity.CLASSES_PER_SIDE[side])
                label = target[j:j+len(y)]
                hit = logits.argmax(2) == label[:,None]
                margin = fusion.stage.target_margin(logits,label)
            pieces.append(tuple(v.cpu() for v in (x,ctx,support,score,old_count,hit,margin,distance)))
        pane = tuple(torch.cat(z) for z in zip(*pieces, strict=True))
        if not all(bool(v.isfinite().all()) for v in pane):
            raise ValueError("Nonfinite CG ranking data")
        panels.append(pane)
        print("PAWR_DONOR_CG_CACHE", side, kind, scene, len(rows), flush=True)
    return panels


@torch.no_grad()
def evaluate(pane, models, cuts, batch):
    x, ctx, support, score, old_count, hits, _, distance = pane
    ref = hits[:,0]
    proposed = hits[:,1:1+len(ACTIONS)]
    legacy = hits[:,1+len(ACTIONS):-3]
    native, pawr, previous = hits[:,-3:].T
    eligible = support.any(1)
    valid = torch.where(eligible)[0]
    order = valid[score[valid].argsort(descending=True, stable=True)]
    methods = {name:torch.full_like(score, j, dtype=torch.long) for j, name in enumerate(ACTIONS)}
    for mode, model in zip(MODES, models, strict=True):
        values = torch.cat([utility(model(a.cuda().float(), b.cuda(), s.cuda())[:,LEARNABLE], mode).cpu()
                            for a,b,s in zip(x.split(batch),ctx.split(batch),support.split(batch),strict=True)])
        methods[mode] = torch.tensor(LEARNABLE)[values.argmax(1)]
        methods[mode + "_without_gain_metric"] = values[:,:3].argmax(1)

    compare = fixed.robust.compare
    every = torch.ones_like(ref)
    i = torch.arange(len(ref))
    base = legacy.any(1)
    no_gain = base | proposed[:, 1:4].any(1)
    full = no_gain | proposed[:, 4:].any(1)
    opportunity = eligible & ~ref
    results = {}
    for j, rate in enumerate(RATES):
        match = torch.zeros_like(eligible)
        match[order[:round(rate*len(ref))]] = True
        results[str(rate)] = {}
        for name, write in (("matched",match), ("calibrated",eligible & (score > cuts[j])), ("all",eligible)):
            result = results[str(rate)][name] = dict(edits=int(write.sum()), windows=int(support[write].sum()), modes={})
            for method, direction in methods.items():
                candidate = proposed[i,direction]
                final = torch.where(write,candidate,ref)
                result["modes"][method] = dict(correct=int(final.sum()),
                    vs_reference=compare(candidate,ref,write), vs_native=compare(final,native,every),
                    vs_pawr=compare(final,pawr,every), vs_previous=compare(final,previous,every),
                    vs_prior_rank=compare(candidate,proposed[:,0],write),
                    vs_native_update=compare(candidate,proposed[:,1],write),
                    distinct=int((write & (distance[i,direction] > 1e-6)).sum()),
                    chosen=torch.bincount(direction[write],minlength=len(ACTIONS)).tolist(),
                    missed=int((write & opportunity & full & ~candidate).sum()),
                    recoverable_rejected=int((~write & opportunity & full).sum()),
                    avoidable_harm=int((write & ref & ~candidate & (legacy.any(1) | proposed.any(1))).sum()))
                if method in MODES:
                    control = proposed[i,methods[method + "_without_gain_metric"]]
                    result["modes"][method]["vs_rank_without_gain_metric"] = compare(candidate,control,write)
    return dict(rows=len(ref), native=int(native.sum()), pawr=int(pawr.sum()), previous=int(previous.sum()), reference=int(ref.sum()),
        eligible=len(valid), original_eligible=int((old_count>0).sum()), common_windows=int(support.sum()),
        original_windows=int(old_count.sum()), oracle_legacy=int((opportunity & base).sum()),
        oracle_controls=int((opportunity & no_gain).sum()), oracle_all=int((opportunity & full).sum()), rates=results)


def run(project, side, out, batch):
    start = time.perf_counter()
    paths, parent = prior.source_parent(project, side)
    recognize = dual.identity.reader(project, side)
    study.smoke(paths, parent, recognize, side)
    direction, rank = fixed.robust.frozen_raw(project, side), adoption.load_rank(project, side)
    width = 32 if side == "wisig" else 128
    fake = torch.randn(2, 256 if side == "wisig" else 8192, dtype=torch.complex64, device="cuda")
    observe(fake, paths, parent, direction, rank, cross.previous.cutoff(project,side), verify=True)
    print("PAWR_DONOR_CG_REAL_CHECKPOINT_NO_QUERY_PASS", side, flush=True)
    bank, (train_rows, cal, *hold) = adoption.source(project,side,sizes=SIZES,seed=SEED,exclude_adoption=True,
        exclude_partitions=((cross.SIZES,cross.SEED),(fusion.SIZES,fusion.SEED),(profile.SIZES,profile.SEED)))
    train = cache(project, side, paths, parent, direction, rank, recognize, bank, train_rows, batch, "fit")
    models = [fit(train, side, mode) for mode in MODES]
    del train
    score_panes = cache(project, side, paths, parent, direction, rank, recognize, bank, cal, batch, "cal")
    accepted = torch.cat([p[3][p[2].any(1)] for p in score_panes[1:]])
    if not len(accepted):
        raise ValueError("No physical candidates on source-U calibration")
    cuts = torch.quantile(accepted, torch.tensor([1-r for r in RATES]))
    compact.save(out/"donor-cg.pt",dict(side=side,models=[v.state_dict() for v in models],modes=MODES,actions=ACTIONS,
                                       cuts=cuts,dose=DOSE,metric_strength=STRENGTH,width=width))
    results = [[evaluate(p,models,cuts,batch) for p in cache(
        project,side,paths,parent,direction,rank,recognize,bank,rows,batch,"held")] for rows in hold]
    dual.bench.write_json(out/"source-u.json",dict(side=side,fit=len(train_rows),calibration=len(cal),hold=[len(r) for r in hold],
        panels=results,dose=DOSE,elapsed_seconds=time.perf_counter()-start,claim="Same-source IQ and frozen-reader pseudo labels only."))
    print("PAWR_DONOR_CG_U_COMPLETE",side,flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("scan",))
    p.add_argument("side", choices=("wisig", "lora"))
    p.add_argument("project", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("--batch", type=int, default=12)
    a = p.parse_args()
    run(a.project,a.side,a.root/a.side,a.batch)
