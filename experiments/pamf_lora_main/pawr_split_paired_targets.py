"""Fit tap-residual and spectral-magnitude targets before training a new selector."""

import argparse
from copy import deepcopy
from functools import partial
from pathlib import Path
import time

import torch
from torch import nn
from torch.nn import functional as F

from . import pawr_split_anchored_turn as turn
from . import pawr_split_cross_window as cross


axis, endpoint, component, q, native = cross.axis, cross.endpoint, cross.component, cross.q, cross.native
marginal, patch, mix, route = cross.marginal, cross.patch, cross.mix, cross.route
DOSE, RATES = cross.DOSE, cross.RATES
SEED, STEPS, TAG = 2026121853, 1050, "PAWR_PAIRED_TARGETS"
GUARD_PARENT = "20261212-phase1-pawr-stage-selector-lora-wisig-s2026121681-r01"
LEGACY = ("direct_a", "split", "paired", "prior_first", "prior_last", "prior_soft")
UPGRADES = ("tap_ratio_full", "tap_ratio_bounded", "tap_ratio_first", "tap_ratio_last", "tap_ratio_radial")
OPTIONS = (*LEGACY, *UPGRADES)
GUARDS = ("usual", "strict_raw", "relaxed_raw")
LAGS = (-2, -1, 1, 2)


def shifted_basis(x):
    """Complex near echoes orthogonal to a scalar rescaling of the current window."""
    samples = torch.arange(x.shape[-1], device=x.device)
    indices = (samples + samples.new_tensor(LAGS)[:, None]).clamp(0, x.shape[-1] - 1)
    copies = x[..., indices]
    energy = x.abs().square().sum(-1, keepdim=True).clamp_min(1e-8)
    coefficient = (copies * x[..., None, :].conj()).sum(-1) / energy
    innovation = copies - coefficient[..., None] * x[..., None, :]
    scale = q.eq.power(innovation).clamp_min(.004).sqrt()
    return innovation / scale[..., None]


@torch.no_grad()
def echo_target(basis, error, ridge=.14):
    matrix = basis.transpose(-1, -2)
    adjoint = matrix.mH / matrix.shape[-2]
    gram = adjoint @ matrix
    diag = torch.eye(len(LAGS), dtype=gram.dtype, device=gram.device)
    fit = torch.linalg.solve(gram + ridge * diag, adjoint @ error[..., None])
    moved = (matrix @ fit).squeeze(-1)
    level = q.eq.power(moved).clamp_min(1e-8).sqrt()
    return moved * (.032 / level).clamp_max(1.)[..., None]


class EchoPrior(nn.Module):
    """Update each native CG prior through identifiable near-tap directions."""

    def __init__(self, parent, late):
        super().__init__()
        self.parent = parent.eval().requires_grad_(False)
        self.late = late
        self.stem = nn.Conv1d(11, 48, 7, padding=3)
        self.blocks = nn.ModuleList(nn.Conv1d(48, 48, 5, dilation=d, padding=2*d) for d in (1, 3, 7))
        self.out = nn.Conv1d(48, len(LAGS)*2 + int(late), 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x):
        hidden = F.silu(self.stem(x))
        for block in self.blocks:
            hidden = hidden + .5 * F.silu(block(hidden))
        values = self.out(hidden).tanh()
        current = torch.complex(x[:, 4], x[:, 5]).unflatten(-1, (-1, 32))
        normal = current / q.eq.power(current).clamp_min(1e-5).sqrt()[..., None]
        shape = shifted_basis(normal)
        coeff = torch.complex(values[:, :len(LAGS)], values[:, len(LAGS):2*len(LAGS)])
        coeff = coeff.unflatten(-1, (-1, 32)).transpose(1, 2)
        update = (.29 * (shape * coeff).sum(-2)).flatten(-2)
        update = torch.stack((update.real, update.imag), 1).clamp(-1., 1.)
        if self.late:
            update = torch.cat((update, .55 * values[:, -1:]), 1)
        return self.parent(x) + .55 * update


def smooth_band(x):
    shape = x.shape
    padded = F.pad(x.reshape(-1, 1, shape[-1]), (3, 3), mode="circular")
    return F.avg_pool1d(padded, 7, stride=1).reshape(shape)


def center_occupied(value, power):
    weighted_mean = (value * power).sum(-1, keepdim=True) / power.sum(-1, keepdim=True).clamp_min(1e-7)
    return value - weighted_mean


def bounded_shape(field, power, support, limit):
    centered = support * center_occupied(field, power * support)
    scale = (limit / centered.abs().amax(-1, keepdim=True).clamp_min(1e-7)).clamp_max(1.)
    return centered * scale


class RatioGain(nn.Module):
    """Apply a positive spectral amplitude ratio directly at a native endpoint."""

    uses_magnitude_response = True

    def __init__(self, parent, late):
        super().__init__()
        self.parent = parent.eval().requires_grad_(False)
        self.late = late
        self.stem = nn.Conv1d(12, 36, 7, padding=3, padding_mode="circular")
        self.layers = nn.ModuleList(nn.Conv1d(36, 36, 7, padding=3*d, dilation=d, padding_mode="circular") for d in (1, 3))
        self.out = nn.Conv1d(36, 1, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def apply_ratio(self, observed, current, innovation):
        y, x, error, old_gain, band = innovation.coefficients(observed, current)
        features = native.spectral_features(y, x, error, old_gain)
        power = x.abs().square()
        local = smooth_band(features[:, :, 0] - features[:, :, 1])
        outside = cross.other_mean(local, 1)
        spread = (cross.other_mean(local.square(), 1) - outside.square()).clamp_min(0.).sqrt()
        support = power / (power + .08 * power.mean(-1, keepdim=True) + 1e-6)
        extra = torch.stack((local, outside, spread, support), 2)
        hidden = F.silu(self.stem(torch.cat((features, extra), 2).flatten(0, 1)))
        for layer in self.layers:
            hidden = hidden + .5 * F.silu(layer(hidden))
        field = self.out(hidden).squeeze(1).unflatten(0, observed.shape[:2]).tanh()
        # Center and bound the final weighted field without reintroducing a constant log gain.
        ratio = bounded_shape(.12 * smooth_band(field), power, support * band, .12).exp()
        return torch.fft.ifft(x * ratio, norm="ortho")

    def restore(self, observed, mid, innovation):
        native_stage = {"late" if self.late else "early": self.parent}
        first, final = native.gain_branch(observed, mid, innovation, **native_stage)
        if self.late:
            return first, self.apply_ratio(observed, final, innovation)
        changed = self.apply_ratio(observed, first, innovation)
        return changed, changed + innovation(observed, changed)


def models_for(parent):
    return nn.ModuleDict({key: model(deepcopy(parent[key]), key.endswith("late"))
                          for model, branch in ((EchoPrior, "dura"), (RatioGain, "gain"))
                          for key in (f"{branch}_early", f"{branch}_late")}).cuda()


def mean_active(error, support):
    return (error * support).sum() / support.sum().clamp_min(1.)


def delay_loss(y, value, target, control, clean):
    width = 32
    goal, quality = mix.local.align_pair(target, control, width)
    rms = q.eq.power(y.unflatten(-1, (-1, width))).clamp_min(1e-7).sqrt()[..., None]
    base = control.unflatten(-1, (-1, width)) / rms
    change = value.unflatten(-1, (-1, width)) / rms - base
    with torch.no_grad():
        need = echo_target(shifted_basis(base), goal/rms - base)
        reliable = ((quality - .23) / .6).clamp(0., 1.) * (~clean[:, None])
        good = reliable * (q.eq.power(need) > 2e-6)
    direct = F.smooth_l1_loss((change - need).abs(), torch.zeros_like(change.real), beta=.012, reduction="none")
    oriented = 1. - mix.correlations(component.local_unit(change, .012), component.local_unit(need, .022))
    unwanted = (change * axis.unit_phase(base).conj()).real.mean(-1).square()
    trust = (q.eq.power(change) * torch.where(clean[:, None], 12., .8)).mean()
    return 34. * mean_active(direct.mean(-1), reliable) + .18 * mean_active(oriented, good) + 1.6*trust + 8.*unwanted.mean()


def amplitude_loss(value, target, control, clean):
    current, ref, goal = (torch.fft.fft(x, norm="ortho") for x in (value, control, target))
    power = ref.abs().square()
    floor = (.045 * power.mean(-1, keepdim=True)).clamp_min(1e-6).sqrt()
    base = (ref.abs() + floor).log()
    signed = smooth_band((goal.abs() + floor).log() - base)
    band = torch.arange(power.shape[-1], device=power.device) != 0
    support = band * power / (power + .08 * power.mean(-1, keepdim=True) + 1e-6)
    desired = bounded_shape(signed, power, support, .075)
    measured = (current.abs() + floor).log() - base
    valid = (power / (power + floor.square())) * (~clean[:, None, None])
    discrepancy = F.smooth_l1_loss(measured, desired, beta=.025, reduction="none")
    angular = (current * ref.conj()).imag / (current.abs()*ref.abs() + floor.square())
    relative = q.eq.power(value-control) / q.eq.power(control).clamp_min(1e-6)
    trust = (relative * torch.where(clean[:, None], 7., .35)).mean()
    return 12. * mean_active(discrepancy, valid) + 2.0 * mean_active(angular.square(), valid) + trust


def objective(y, first, final, target, base_first, base_final, clean, *, early, side):
    terms = ((first, base_first, .72), (final, base_final, .28)) if early else ((final, base_final, 1.),)
    if y.ndim == 2:
        return sum(weight * delay_loss(y, value, target, before, clean) for value, before, weight in terms)
    return sum(weight * amplitude_loss(value, target, before, clean) for value, before, weight in terms)


def frozen_guard(project, side):
    old = torch.load(project/"runs"/GUARD_PARENT/side/"stage-selector.pt", map_location="cpu", weights_only=True)
    cut = old["clean_cut"]
    if (old["side"] != side or tuple(old["names"]) != q.NAMES or old["dose"] != DOSE
            or cut.shape != (2,) or not bool(cut.isfinite().all()) or cut[0] < cut[1]):
        raise ValueError("Wrong frozen side or clean guard contract")
    return cut


@torch.no_grad()
def observe(y, modules, state, paired):
    reference, old, new, prior, polar = native.trace_variants(state[0], y, modules)
    end, mid = reference
    refs, menu, _, _, support, a, cl = q.observe(y, lambda _: (end[:, 0], mid[:, 0]), *state[1:])
    ref = refs[:, 1]
    width = ref.shape[-1] // support.shape[1]
    block = ref.unflatten(-1, (-1, width))
    d, g = axis.stage_pair(old, width)
    nd, ng = axis.stage_pair(new, width)
    pd, pg = axis.stage_pair(prior, width)
    soft_d, soft_g = axis.branch_axis(*axis.stage_pair(polar, width), axis.unit_phase(block), False)
    w = marginal.weighted
    direct, history = w(d, g), w(pd, pg)
    prior_soft = w(turn.turn(d, soft_d, .30), turn.turn(g, soft_g, .30))
    split = (menu[:, (2, 0, 1)] - ref[:, None]).unflatten(-1, (-1, width))
    (orig, _), (stage, valid) = mix.stage_basis(y, ref, end, mid, width)
    f, fg, gram, grad, _ = mix.features(y, ref, stage, valid)
    pair, _ = mix.branch_proposals(orig, stage, (f, fg, gram, grad), paired)
    regions = patch.quarters(support.shape[1], y.device)
    first, last = patch.replace_local(direct, history, regions[[0, 3]]).unbind(1)

    def local(region):
        return w(torch.where(region[:, None], nd, d), torch.where(region[:, None], ng, g))

    proposed = (w(nd, ng), w(turn.turn(d, nd, .40), turn.turn(g, ng, .40)), local(regions[0]), local(regions[3]),
                w(nd, axis.projected(ng, axis.unit_phase(block), False)))
    candidates = (direct, split, pair[:, (3, 4, 5)], first, last, prior_soft, *proposed)
    radial_old = w(d, axis.projected(g, axis.unit_phase(block), False))
    baseline = (direct, direct, direct, direct, radial_old)
    controls = tuple(arm for refdir, change in zip(baseline, proposed, strict=True)
                     for arm in turn.component_controls(refdir, change))
    stack = torch.cat((torch.stack(candidates, 1).flatten(1, 2), torch.stack(controls, 1), radial_old[:, :1]), 1)
    wave, support, _ = component.render(y, ref, stack[:, None], support)
    eligible = support.sum(1).clamp_min(1)
    difference = torch.stack((1-cross.alignment(nd, d), 1-cross.alignment(ng, g)), 1)
    rotation = (difference * support[:, None]).sum(-1) / eligible[:, None]
    return refs, wave[:, 0], support, a[:, 1], cl, rotation


@torch.no_grad()
def collect(project, side, modules, state, paired, reader, bank, rows, batch):
    clean = bank["clean"][rows.tolist()]
    pseudo = torch.cat([reader(x.cuda()).argmax(1) for x in clean.split(batch)])
    comp, amp, dose, cap = q.compact.teacher(project, side)
    views = []
    for view, received in enumerate(q.prior.prev.source_views(project, side, bank, rows)):
        cache = []
        for i in range(0, len(rows), batch):
            y = received[i:i+batch].cuda()
            refs, wave, support, value, score, rotation = observe(y, modules, state, paired)
            baseline = refs[:, 2 if side == "wisig" else 3]
            frozen = q.compact.forward(comp, amp, dose, cap, y)
            iq = torch.cat((wave, torch.stack((y, refs[:, 1], baseline, frozen), 1)), 1)
            logits = q.study.classified(reader, iq, batch, q.dual.identity.CLASSES_PER_SIDE[side])
            expected = pseudo[i:i+len(y)]
            hits = logits.argmax(2) == expected[:, None]
            cache.append(tuple(x.cpu() for x in (hits, support, value, score, rotation)))
        views.append(tuple(torch.cat(b) for b in zip(*cache, strict=True)))
        print(f"{TAG}_HELD", side, view, len(rows), flush=True)
    return views


def assess(view, threshold, cut, guard, *, legacy=LEGACY, upgrades=UPGRADES,
           alternate_parent="tap_ratio_radial", additional_guards=()):
    hit, support, a, cl, rotation = view
    options = (*legacy, *upgrades)
    available = support.any(1)
    count = 3 * len(options)
    joint, dura, gain = hit[:, :count].unflatten(1, (len(options), 3)).unbind(2)
    controls = hit[:, count:count+2*len(upgrades)]
    radial_parent = hit[:, -5]
    raw, ref, native_hit, fixed = hit[:, -4:].T
    every = torch.ones_like(raw)
    cmp = q.ratio.residual.fixed.robust.compare
    standard = cl >= cut
    fallback = tuple(zip(GUARDS, (standard, standard | (cl >= guard[0]), standard | (cl >= guard[1])), strict=True))
    fallback += tuple((name, standard | mask) for name, mask in additional_guards)
    base_hit = joint[:, 0]
    novel = ~joint[:, :len(legacy)].any(1) & joint[:, len(legacy):].any(1)
    result = dict(rows=len(raw), native=int(native_hit.sum()), pawr=int(fixed.sum()), ref=int(ref.sum()),
                  support=int(available.sum()), windows=int(support.sum()), coverage={})
    for k, rate in enumerate(RATES):
        page = result["coverage"][str(rate)] = {}
        for key, write in (("fixed", available & (a > threshold[k])), ("matched", q.stage.ranked_write(available, a, rate))):
            entry = page[key] = dict(writes=int(write.sum()), novel=int((write & ~ref & novel).sum()),
                possible=int((write & ~base_hit & joint.any(1)).sum()), options={}, replacements={}, guard={})
            usual = torch.where(standard, raw, ref)
            only = write[:, None] & joint & ~dura & ~gain & ~base_hit[:, None]
            for i, name in enumerate(options):
                out = torch.where(write, joint[:, i], usual)
                entry["options"][name] = dict(vs_native=cmp(out, native_hit, every), vs_pawr=cmp(out, fixed, every),
                    vs_direct=cmp(joint[:, i], base_hit, write), vs_gain=cmp(joint[:, i], gain[:, i], write),
                    vs_dura=cmp(joint[:, i], dura[:, i], write), joint_only_repairs=int(only[:, i].sum()))
            for j, name in enumerate(upgrades):
                arm = joint[:, len(legacy)+j]
                same_coordinate = radial_parent if name == alternate_parent else base_hit
                entry["replacements"][name] = dict(both=cmp(arm, same_coordinate, write),
                    dura=cmp(arm, controls[:, 2*j], write), gain=cmp(arm, controls[:, 2*j+1], write))
            for g, mask in fallback:
                added = ~write & mask & ~standard
                raw_only = torch.where(mask, raw, ref)
                out = torch.where(write[:, None], joint, raw_only[:, None])
                entry["guard"][g] = dict(additional_raw=int(added.sum()), vs_usual=cmp(raw, usual, added),
                    vs_native={n: cmp(x, native_hit, every) for n, x in zip(options, out.T, strict=True)},
                    vs_pawr={n: cmp(x, fixed, every) for n, x in zip(options, out.T, strict=True)})
            entry["turn_mean"] = rotation[write].mean(0).tolist() if bool(write.any()) else [0., 0.]
    return result


def run(project, side, out, batch):
    start = time.perf_counter()
    paths, selector = q.prior.source_parent(project, side)
    reader = q.dual.identity.reader(project, side)
    q.study.smoke(paths, selector, reader, side)
    state = (paths, selector, q.ratio.adoption.load_rank(project, side), q.ratio.residual.fixed.robust.frozen_raw(project, side),
             q.ratio.load_paths(project, side), q.m.frozen_gates(project, side), q.cg.cross.previous.cutoff(project, side))
    reference, paired, threshold, cut = route.parent_models(project, side)
    old = endpoint.load_parent(project, side, threshold, cut)
    prior = axis.load_patch(project, side, old, threshold, cut)
    polar = cross.load_polar(project, side, old, threshold, cut)
    guard = frozen_guard(project, side)
    torch.manual_seed(SEED)
    new = models_for(old)
    modules = (reference, old, new, prior, polar)
    with torch.no_grad():
        y = torch.randn(2, 256 if side == "wisig" else 8192, device="cuda", dtype=torch.complex64)
        refs, wave, _, _, _, rot = observe(y, modules, state, paired)
        torch.testing.assert_close(endpoint.common_reference(y, paths, selector), refs[:, 1], rtol=3e-5, atol=3e-6)
        start_index = 3*len(LEGACY)
        torch.testing.assert_close(wave[:, :3], wave[:, start_index:start_index+3], rtol=3e-5, atol=5e-6)
        if wave.shape[1] != 3*len(OPTIONS)+2*len(UPGRADES)+1 or not bool(rot.isfinite().all()):
            raise ValueError("Unexpected paired-target smoke result")
    print(f"{TAG}_REAL_CHECKPOINT_NO_QUERY_PASS", side, flush=True)
    excluded = tuple(((450, 450), prior) for prior in (marginal.SEED, patch.SEED, axis.SEED, cross.SEED))
    bank, branch, _, _, _, held, panels = marginal.source_roles(project, side, seed=SEED, extra_exclusions=excluded)
    cache = native.fit_cache(project, side, paths, bank, branch, batch)
    trace = native.train(paths, new, cache, side, objective=objective, steps=STEPS, seed=SEED, lr=.00039, control=old)
    new.eval().requires_grad_(False)
    del cache
    q.compact.save(out/"paired-targets.pt", dict(side=side, parent=endpoint.PARENT, dose=DOSE, options=OPTIONS,
        adapter=new.state_dict(), threshold=threshold, clean_cut=cut, guards=guard))
    results = [[assess(v, threshold, cut, guard) for v in collect(project, side, modules, state, paired, reader, held, rows, batch)]
               for rows in panels]
    q.dual.bench.write_json(out/"source-u.json", dict(side=side, dose=DOSE, branch_fit=len(branch),
        hold=[len(r) for r in panels], readouts=OPTIONS, guards=guard.tolist(), traces=trace, panels=results,
        elapsed_seconds=time.perf_counter()-start,
        claim="Single-side paired IQ branch fit, equal-dose source-U candidate and fallback audit. No ranking fit or sealed data."))
    print(f"{TAG}_U_COMPLETE", side, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=("scan",))
    p.add_argument("side", choices=("wisig", "lora"))
    p.add_argument("project", type=Path)
    p.add_argument("run", type=Path)
    args = p.parse_args()
    out = args.run/args.side
    if (out/"paired-targets.pt").exists() or (out/"source-u.json").exists():
        raise FileExistsError("Paired target output already exists")
    run(args.project, args.side, out, 24 if args.side == "wisig" else 8)
