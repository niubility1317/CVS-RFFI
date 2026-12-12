"""Estimate calibrated DURA, gain and interaction updates at the emitted IQ reference."""

import argparse
from pathlib import Path
import time

import torch
from torch import nn

from . import pawr_identity_route_study as source_data
from . import pawr_split_conditional_measurement as parent


q, native, mix = parent.q, parent.native, parent.mix
power, unit = q.eq.power, q.eq.unit_direction
SEED = 2026121883
PARENT = "20261212-phase1-pawr-conditional-measurement-lora-wisig-s2026121873-r01"
TAG = "PAWR_PHYSICAL_RESPONSE"
BRANCH_STEPS, MIX_STEPS = 1150, 1050
LEGACY = ("direct_a", "paired_target_first", "trust_joint")
NAMES = ("natural", "half", "natural_fixed", "two_edits", "sum", "fitted", "marginal")
ARMS = ("joint", "dura", "gain", "early_dura", "late_gain", "shrink_dura", "signed_gain")
RATES = parent.targets.RATES


def rms(z):
    return power(z).clamp_min(1e-18).sqrt()


def corr(a, b):
    return (unit(a) * unit(b).conj()).real.mean(-1)


def limit(z, cap):
    return z * (cap / z.abs().clamp_min(1e-12)).amin(-1, keepdim=True).clamp_max(1.)


def branch_features(y, first, second):
    fields = [y.abs().amax(-1).log1p(), corr(first, second)]
    for z in (first, second):
        fields.extend(((rms(z)*50.).log1p(), corr(y, z), corr(1j*y, z),
                       corr(z[..., 1:], z[..., :-1]), (z.abs().amax(-1)/rms(z)).log1p()))
    return torch.stack(fields, -1).clamp(-12., 12.)


class LocalCoefficients(nn.Module):
    def __init__(self, size, outputs):
        super().__init__()
        self.local = nn.Sequential(nn.Linear(size, 48), nn.SiLU(), nn.Linear(48, 32), nn.SiLU())
        self.out = nn.Sequential(nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, outputs))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def forward(self, x):
        h = self.local(x)
        return self.out(torch.cat((h, parent.cross.other_mean(h, 1)), -1))


class Branch(nn.Module):
    """Use only the received IQ and two fields from this branch."""
    def __init__(self):
        super().__init__()
        self.net = LocalCoefficients(12, 2)

    def forward(self, y, first, second):
        a, b = self.net(branch_features(y, first, second)).tanh().unbind(-1)
        # Do not turn a very small physical change into a full-strength unit direction.
        raw = second/rms(second).clamp_min(.04)[..., None]
        return (.006 + .014*a)[..., None]*unit(first) + (.045*b)[..., None]*raw


class Blend(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = LocalCoefficients(19, 3)

    def forward(self, y, ref, d, g, k):
        e = y-ref
        features = [corr(d, g), corr(g, k), corr(k, d), rms(e).log()]
        for z in (d, g, k):
            features.extend(((rms(z)*50.).log1p(), corr(z, ref), corr(z, e), corr(1j*z, ref),
                             corr(z[..., 1:], z[..., :-1])))
        weights = self.net(torch.stack(features, -1).clamp(-12., 12.)).sigmoid()
        a, b, c = weights.unbind(-1)
        return a[..., None]*d + b[..., None]*g + (2.*c)[..., None]*k


def new_models():
    return nn.ModuleDict(dict(dura=Branch(), gain=Branch(), fitted=Blend(), marginal=Blend()))


def basis(y, modules, state, paired):
    observed, fields = parent.observe(y, modules, state, paired, return_basis=True)
    refs, wave, natural, _, support, score, clean, _, _ = observed
    base = refs[:, 1]
    width = fields[0].shape[-1]
    receive = y.unflatten(-1, (-1, width))
    level = rms(receive).clamp_min(1e-6)[..., None]
    ref = base.unflatten(-1, (-1, width))
    physical = (natural[:, -1]-base).unflatten(-1, (-1, width))
    scaled = tuple(v/level for v in (receive, ref, *fields, physical))
    legacy = wave[:, [parent.OPTIONS.index(n) for n in LEGACY], 0]
    return scaled, support, (refs, legacy, natural[:, -1], score, clean, level)


@torch.no_grad()
def make_cache(project, side, bank, train, modules, state, paired, batch):
    cache = []
    for view, signals in enumerate(source_data.source_views(project, side, bank, train)):
        for i in range(0, len(train), batch):
            y = signals[i:i+batch].cuda()
            z, support, (refs, _, _, _, _, level) = basis(y, modules, state, paired)
            clean = bank["clean"][train[i:i+len(y)].tolist()].cuda()
            want, quality = mix.local.align_pair(clean, refs[:, 1], z[0].shape[-1])
            valid = ((quality-.25)/.55).clamp(0., 1.) * support
            flags = torch.full_like(quality, view == 0, dtype=torch.bool)
            delta = want/level - z[1]
            cache.append(tuple(v.cpu() for v in (*z, delta, valid, flags)))
        print(f"{TAG}_CACHE", side, view, len(train), flush=True)
    return parent.pack_cache(cache)


def cost(z, target):
    return power(z) - 2.*(z*target.conj()).real.mean(-1)


def fit_one(net, stage, models, cache, side):
    branch = stage in ("dura", "gain")
    steps = BRANCH_STEPS if branch else MIX_STEPS
    optimizer = torch.optim.AdamW(net.parameters(), lr=.00065, weight_decay=.015)
    rng = torch.Generator().manual_seed(SEED + int(branch))
    log = []
    for step in range(1, steps+1):
        rows = torch.randint(len(cache[0]), (24,), generator=rng)
        y, ref, d0, d1, g0, g1, k, target, weight, clean = (v[rows].cuda() for v in cache)
        cap = q.eq.AMP_CAP*ref.abs()+1e-8
        if branch:
            value = net(y, d0, d1) if stage == "dura" else net(y, g0, g1)
        else:
            with torch.no_grad():
                d = models.dura(y, d0, d1)
                g = models.gain(y, g0, g1)
            value = net(y, ref, d, g, k)
        actual = limit(value, cap)
        risk = cost(actual, target)
        objective = risk + 1.5*risk.relu() + .12*power(actual)
        if stage == "marginal":
            # Compare against both isolated directions at the joint window budget.
            # Stop gradients through the comparators so training cannot spoil the single arms.
            matched, alternatives = match_controls(actual, torch.stack((d, g), 1), cap)
            single = cost(alternatives.detach(), target[:, None])
            matched_risk = cost(matched, target)
            objective = objective + .85*(matched_risk[:, None]-single).relu().sum(1)
        objective = torch.where(clean, 25.*power(actual), objective)
        loss = 1e3*parent.targets.mean_active(objective, weight)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 2.)
        optimizer.step()
        if step in (1, 500, steps):
            if not bool(loss.isfinite()):
                raise ValueError("Nonfinite emitted-waveform loss")
            log.append(float(loss.detach()))
            print(f"{TAG}_FIT", side, stage, step, log[-1], flush=True)
    net.eval().requires_grad_(False)
    return log


def match_controls(joint, alternatives, cap):
    """One real scale per direction and window, including the joint when a control binds."""
    with torch.no_grad():
        axes = unit(alternatives)
        capacity = (cap[:, None] / axes.abs().clamp_min(1e-12)).amin((1, 3))
        feasible = (power(alternatives) > 1e-16).all(1)
        wanted = power(joint).sqrt()
        factor = (capacity / wanted.clamp_min(1e-12)).clamp_max(1.) * feasible
    return joint*factor[..., None], axes*(wanted*factor)[:, None, :, None]


@torch.no_grad()
def proposals(models, data, support):
    y, ref, d0, d1, g0, g1, k = data
    d, g = models.dura(y, d0, d1), models.gain(y, g0, g1)
    controls = torch.stack((d, g, d0, g0, d1, g1), 1)
    eligible = support & (power(controls)>1e-16).all(1)
    cap = q.eq.AMP_CAP*ref.abs()+1e-8
    fixed = torch.where((power(k)>1e-14)[..., None], .006*unit(k), torch.zeros_like(k))
    two = .5*(d+g)
    options = (k, .5*k, fixed, two, two+k, models.fitted(y, ref, d, g, k), models.marginal(y, ref, d, g, k))
    all_fields, clipped, unconstrained = [], [], []
    for value in options:
        actual = limit(value, cap)*eligible[..., None]
        unconstrained.append(actual)
        shared, single = match_controls(actual, controls, cap)
        all_fields.append(torch.cat((shared[:, None], single), 1))
        saturated = (unit(controls).abs()*rms(actual)[:, None, :, None] > cap[:, None]).any(-1)
        clipped.append(saturated)
    delta = torch.stack(all_fields, 1)
    sizes = power(delta).sqrt()
    if (not bool(delta.isfinite().all()) or (delta.abs()-cap[:, None, None]).amax()>2e-6
            or (sizes-sizes[:, :, :1]).abs().amax()>2e-6):
        raise ValueError("Single-path control did not preserve actual local RMS or amplitude limit")
    return delta, eligible, torch.stack(clipped, 1), torch.stack(unconstrained, 1)


def summarize(hit, support, score, clean, dose, clipped, chosen, threshold, cut):
    n = len(NAMES)*len(ARMS)
    pred = hit[:, :n].unflatten(1, (len(NAMES), len(ARMS)))
    actual = hit[:, n:n+len(NAMES)]
    old = hit[:, n+len(NAMES):-5]
    raw, ref, native_hit, pawr, original = hit[:, -5:].T
    valid = support.any(1)
    fallback = torch.where(clean >= cut, raw, ref)
    cmp = q.ratio.residual.fixed.robust.compare
    everyone = torch.ones_like(valid)
    stats = dict(rows=len(hit), native=int(native_hit.sum()), pawr=int(pawr.sum()), ref=int(ref.sum()),
                 support=int(valid.sum()), reference_endpoints=torch.bincount(chosen, minlength=2).tolist(),
                 original_differences=int((actual[:, 0] != original).sum()), coverage={})
    for i, rate in enumerate(RATES):
        page = stats["coverage"][str(rate)] = {}
        for mode, write in (("fixed", valid & (score > threshold[i])), ("matched", q.stage.ranked_write(valid, score, rate))):
            after = lambda h: torch.where(write, h, fallback)
            mask = support & write[:, None]
            base = dict(writes=int(write.sum()), windows=int(mask.sum()), options={}, legacy={})
            page[mode] = base
            for j, name in enumerate(LEGACY):
                value = after(old[:, j])
                base["legacy"][name] = dict(vs_native=cmp(value, native_hit, everyone), vs_pawr=cmp(value, pawr, everyone))
            base["novel"] = int((write & ~ref & ~old.any(1) & pred[:, :, 0].any(1)).sum())
            for j, name in enumerate(NAMES):
                event = pred[:, j, 0]
                joint = after(event)
                extra = write & event & ~pred[:, j, 1] & ~pred[:, j, 2] & ~ref
                base["options"][name] = dict(
                    vs_native=cmp(joint, native_hit, everyone), vs_pawr=cmp(joint, pawr, everyone),
                    actual_vs_native=cmp(after(actual[:, j]), native_hit, everyone),
                    actual_vs_pawr=cmp(after(actual[:, j]), pawr, everyone),
                    actual_vs_matched=cmp(actual[:, j], event, write),
                    vs_ref=cmp(event, ref, write), vs_original=cmp(event, original, write),
                    vs_direct=cmp(event, old[:, 0], write), vs_first=cmp(event, old[:, 1], write),
                    against={key:cmp(event, pred[:, j, k], write) for k, key in enumerate(ARMS) if k},
                    joint_only=int(extra.sum()), exclusive=int((extra & ~pred[:, j, 3:].any(1)).sum()),
                    active=int((write & (dose[:, 0, j]>1e-6)).sum()), rms_sum=float(dose[write, 0, j].double().sum()),
                    original_rms_sum=float(dose[write, 1, j].double().sum()),
                    reduced_windows=int((clipped[:, j].any(1) & mask).sum()),
                    cap_windows=(clipped[:, j] & mask[:, None]).sum((0, 2)).tolist())
    return stats


@torch.no_grad()
def evaluate(project, side, bank, rows, modules, state, paired, models, reader, batch, threshold, cut):
    clean = bank["clean"][rows.tolist()]
    labels = torch.cat([reader(x.cuda()).argmax(1) for x in clean.split(batch)])
    comp, amp, dose, cap = q.compact.teacher(project, side)
    results = []
    for v, signals in enumerate(source_data.source_views(project, side, bank, rows)):
        chunks = []
        for i in range(0, len(rows), batch):
            y = signals[i:i+batch].cuda()
            data, support, info = basis(y, modules, state, paired)
            refs, old, original, score, cl, level = info
            delta, valid, clipped, unscaled = proposals(models, data, support)
            ref = refs[:, 1]
            fields = (delta*level[:, None, None]).flatten(-2)
            waves = ref[:, None, None]+fields
            actual = (unscaled*level[:, None]).flatten(-2)
            amplitude = torch.stack((rms(fields[:, :, 0]), rms(actual)), 1)/rms(y)[:, None, None]
            reference_idx = power(ref[:, None]-refs[:, 2:4]).argmin(1)
            native_iq = refs[:, 2 if side == "wisig" else 3]
            fixed = q.compact.forward(comp, amp, dose, cap, y)
            iq = torch.cat((waves.flatten(1, 2), ref[:, None]+actual, old,
                            torch.stack((y, ref, native_iq, fixed, original), 1)), 1)
            logits = q.study.classified(reader, iq, batch, q.dual.identity.CLASSES_PER_SIDE[side])
            if not bool(logits.isfinite().all() and amplitude.isfinite().all()):
                raise ValueError("Nonfinite source prediction")
            hit = logits.argmax(2) == labels[i:i+len(y), None]
            chunks.append(tuple(z.cpu() for z in (hit, valid, score, cl, amplitude, clipped, reference_idx)))
        results.append(summarize(*(torch.cat(v) for v in zip(*chunks, strict=True)), threshold, cut))
        print(f"{TAG}_HELD", side, v, len(rows), flush=True)
    return results


def load_equation(project, side, threshold, cut):
    saved = torch.load(project/"runs"/PARENT/side/"conditional-measurement.pt", map_location="cpu", weights_only=True)
    if (saved["side"] != side or saved["parent"] != parent.PARENT or saved["dose"] != parent.DOSE
            or tuple(saved["options"]) != parent.OPTIONS or not torch.equal(saved["threshold"], threshold)
            or not torch.equal(saved["clean_cut"], cut)):
        raise ValueError("Mismatch in source-only measurement model")
    mean, trust = parent.ConditionalMeasurement().cuda(), parent.ResponseTrust().cuda()
    mean.load_state_dict(saved["mean_precision"], strict=True)
    trust.load_state_dict(saved["trust"], strict=True)
    return mean.eval().requires_grad_(False), trust.eval().requires_grad_(False)


def run(project, side, out, batch):
    start = time.perf_counter()
    paths, selector = q.prior.source_parent(project, side)
    reader = q.dual.identity.reader(project, side)
    q.study.smoke(paths, selector, reader, side)
    state = (paths, selector, q.ratio.adoption.load_rank(project, side), q.ratio.residual.fixed.robust.frozen_raw(project, side),
             q.ratio.load_paths(project, side), q.m.frozen_gates(project, side), q.cg.cross.previous.cutoff(project, side))
    reference, paired, threshold, cut = parent.route.parent_models(project, side)
    old = parent.endpoint.load_parent(project, side, threshold, cut)
    history = parent.axis.load_patch(project, side, old, threshold, cut)
    source = parent.previous.read_pair_parent(project, side, old, threshold, cut)
    late, precision = parent.load_measurement_parent(project, side, old, source, threshold, cut)
    mean, trust = load_equation(project, side, threshold, cut)
    modules = reference, old, history, source, late, precision, mean, trust
    torch.manual_seed(SEED)
    models = new_models().cuda()
    with torch.no_grad():
        y = torch.randn(3, 256 if side == "wisig" else 8192, dtype=torch.complex64, device="cuda")
        data, support, (refs, _, original, _, _, level) = basis(y, modules, state, paired)
        _, valid, _, unscaled = proposals(models, data, support)
        torch.testing.assert_close(refs[:, 1], parent.endpoint.common_reference(y, paths, selector), rtol=3e-5, atol=3e-6)
        torch.testing.assert_close((unscaled[:, 0]*level).flatten(-2),
                                   ((original-refs[:, 1]).reshape_as(data[0])*valid[..., None]).flatten(-2),
                                   rtol=3e-5, atol=3e-6)
    print(f"{TAG}_REAL_CHECKPOINT_NO_QUERY_PASS", side, flush=True)
    excluded = tuple(((450, 450), p) for p in (parent.marginal.SEED, parent.patch.SEED, parent.axis.SEED,
                     parent.cross.SEED, parent.targets.SEED, parent.previous.SEED, parent.SEED))
    bank, train, _, _, _, held, panels = parent.marginal.source_roles(project, side, seed=SEED, extra_exclusions=excluded)
    cache = make_cache(project, side, bank, train, modules, state, paired, batch)
    traces = {key:fit_one(model, key, models, cache, side) for key,model in models.items()}
    del cache
    q.compact.save(out/"physical-response.pt", dict(side=side, parent=PARENT, names=NAMES, arms=ARMS,
                   state=models.state_dict(), threshold=threshold, clean_cut=cut))
    results = [evaluate(project, side, held, rows, modules, state, paired, models, reader, batch, threshold, cut)
               for rows in panels]
    q.dual.bench.write_json(out/"source-u.json", dict(side=side, parent=PARENT, branch_fit=len(train),
        hold=[len(r) for r in panels], options=NAMES, arms=ARMS, panels=results, training=traces,
        updated_parameters={k:sum(p.numel() for p in m.parameters()) for k, m in models.items()},
        elapsed_seconds=time.perf_counter()-start,
        claim="Paired emitted-reference training, independent single-direction controls at matched local power."))
    print(f"{TAG}_U_COMPLETE", side, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=("scan",))
    p.add_argument("side", choices=("wisig", "lora"))
    p.add_argument("project", type=Path)
    p.add_argument("run", type=Path)
    args = p.parse_args()
    out = args.run/args.side
    if any((out/f).exists() for f in ("physical-response.pt", "source-u.json")):
        raise FileExistsError("Physical response output already exists")
    run(args.project, args.side, out, 48 if args.side == "wisig" else 16)
