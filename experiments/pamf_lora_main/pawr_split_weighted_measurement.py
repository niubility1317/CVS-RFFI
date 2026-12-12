"""Compare gain as an amplitude update and as late-CG measurement precision."""

import argparse
from copy import deepcopy
from functools import partial
from pathlib import Path
import time

import torch
from torch import nn
from torch.nn import functional as F

from . import pawr_split_anchored_turn as turn
from . import pawr_split_paired_targets as targets


axis, endpoint, component, q, native = targets.axis, targets.endpoint, targets.component, targets.q, targets.native
marginal, patch, mix, route, cross = targets.marginal, targets.patch, targets.mix, targets.route, targets.cross
DOSE = targets.DOSE
PARENT = "20261212-phase1-pawr-paired-targets-lora-wisig-s2026121853-r01"
SEED, STAGE_STEPS, PRECISION_STEPS, GUARD_STEPS = 2026121863, 950, 1100, 750
TAG = "PAWR_WEIGHTED_MEASUREMENT"
LEGACY = ("direct_a", "split", "paired", "prior_first", "prior_last", "paired_target_first")
UPGRADES = ("late_only", "late_amplitude", "late_precision", "late_joint", "late_joint_first", "late_joint_bounded")
OPTIONS = (*LEGACY, *UPGRADES)
EXTRA_GUARDS = ("independent_strict", "independent_relaxed")


class LateTrust(nn.Module):
    """Interpolate two frozen late priors using opposite-window delay evidence."""

    def __init__(self, original, echo):
        super().__init__()
        self.original = deepcopy(original).eval().requires_grad_(False)
        self.echo = deepcopy(echo).eval().requires_grad_(False)
        self.encoder = nn.Sequential(nn.Conv1d(13, 32, 5, padding=2), nn.SiLU(), nn.Conv1d(32, 24, 5, padding=4, dilation=2),
                                     nn.SiLU(), nn.Conv1d(24, 1, 1))
        nn.init.zeros_(self.encoder[-1].weight)
        nn.init.zeros_(self.encoder[-1].bias)

    def forward(self, data):
        local = cross.window_cosine(cross.velocity(data[:, 4:6]), data[:, 6:8], 32)
        peer = local.unflatten(-1, (-1, 2)).mean(-2).flip(-1).repeat(1, local.shape[-1]//2)
        agreement = (.15 + 1.4*(local * peer).clamp_min(0.).sqrt()).clamp_max(1.)
        context = torch.stack((local, peer), 1).repeat_interleave(32, -1)
        strength = self.encoder(torch.cat((data, context), 1)).unflatten(-1, (-1, 32)).mean(-1).clamp(0., 1.)
        gate = (strength*agreement[:, None]).repeat_interleave(32, -1)
        previous = self.original(data)
        return torch.lerp(previous, self.echo(data), gate)


class SpectralPrecision(nn.Module):
    """Infer bounded relative precision from real-gain stage observations."""

    def __init__(self):
        super().__init__()
        self.local = nn.Sequential(nn.Conv1d(8, 32, 7, padding=3, padding_mode="circular"), nn.SiLU(),
            nn.Conv1d(32, 32, 7, padding=9, dilation=3, padding_mode="circular"), nn.SiLU(), nn.Conv1d(32, 1, 1))
        nn.init.zeros_(self.local[-1].weight)
        nn.init.zeros_(self.local[-1].bias)

    def forward(self, feature):
        log_weight = self.local(feature.flatten(0, 1))[:, 0].unflatten(0, feature.shape[:2]).tanh()
        return .56*(log_weight - log_weight.mean(-1, keepdim=True))


def precision_features(observed, mid, innovation):
    y, x, error, gain, _ = innovation.coefficients(observed, mid)
    feature = native.spectral_features(y, x, error, gain)
    if observed.shape[-1] != 32:
        feature = feature.unflatten(-1, (256, -1)).mean(-1)
    return feature


def precision_blocks(log_weight):
    if log_weight.shape[-1] == 32:
        return log_weight.exp()
    return log_weight.flatten(0, 1).repeat_interleave(4, 0)[:, None].exp()


def apply_precision(value, bands):
    spectrum = torch.fft.fft(value.unflatten(-1, bands.shape[-2:]), norm="ortho")
    return torch.fft.ifft(spectrum * bands, norm="ortho").flatten(-2)


def weighted_cg(action, prior, current, variance, measurement, shift, *, bands):
    """Solve the late normal equations under D^(1/2) F* W F D^(1/2)."""
    from experiments.pamf_action_restore.models import SCALE
    from experiments.pamf_action_restore.operators import real_dot

    diagonal = (1. + shift).sqrt()

    def weight(value):
        return diagonal * apply_precision(diagonal*value, bands) / variance

    def normal(value):
        return action.adjoint(weight(action(value))) + value/(SCALE**2)

    delta = current - prior
    residual = action.adjoint(weight(measurement)) - delta/(SCALE**2)
    direction = residual
    energy = real_dot(residual, residual)
    for step in range(2):
        moved = normal(direction)
        size = energy / real_dot(direction, moved).clamp_min(1e-20)
        delta = delta + size[:, None]*direction
        if step == 0:
            residual = residual - size[:, None]*moved
            remaining = real_dot(residual, residual)
            direction = residual + (remaining/energy.clamp_min(1e-20))[:, None]*direction
            energy = remaining
    return prior + delta


def train_precision(paths, side, cache):
    from experiments.pamf_r46_cuda_graph.program import StaticAction

    dura, gain = cache
    innovation = paths.gain.core.innovation if hasattr(paths.gain, "tracker") else paths.gain.innovation
    per_packet = len(dura[0]) // len(gain[0])
    if len(dura[0]) != per_packet*len(gain[0]) or per_packet != {"wisig": 1, "lora": 8}[side]:
        raise ValueError("Paired packet and measurement calibration rows differ")
    model = SpectralPrecision().cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.00045, weight_decay=.01)
    generator = torch.Generator().manual_seed(SEED + 16)
    logs = []
    for step in range(1, PRECISION_STEPS+1):
        with torch.no_grad():
            index = torch.randint(len(gain[0]), (14,), generator=generator)
            index_d = (index[:, None]*per_packet + torch.arange(per_packet)).flatten()
            observed, mid, _, _, _, clean = (x[index].cuda() for x in gain)
            received, _, kernel, main, image, _, intended, _, _, clean_d = (x[index_d].cuda() for x in dura)
            measurement = received - StaticAction(kernel, main, image)(intended)
            spectrum = measurement.reshape(index.numel(), 8, -1)
            power = torch.fft.fft(spectrum, norm="ortho").abs().square()
            power = targets.smooth_band(power)
            power = power/power.mean(-1, keepdim=True).clamp_min(1e-7)
            feature = precision_features(observed, mid, innovation)
            if step == 1 and not torch.equal(clean.repeat_interleave(per_packet), clean_d):
                raise ValueError("Source frame/tile augmentation roles differ")
        logw = model(feature)
        cost = .5*(power*logw.exp() - logw).mean((1, 2))
        active = (~clean).float()
        penalty = (logw.square().mean((1, 2))*torch.where(clean, .60, .10)).mean()
        loss = targets.mean_active(cost, active) + penalty
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 2.)
        optimizer.step()
        if step in (1, 350, 700, PRECISION_STEPS):
            if not bool(loss.isfinite()):
                raise ValueError("Nonfinite covariance fit")
            logs.append(float(loss.detach()))
            print(f"{TAG}_PRECISION_FIT", side, step, logs[-1], flush=True)
    return model.eval().requires_grad_(False), logs


def reference_features(y, endpoints):
    signals = torch.cat((y[:, None], endpoints), 1)
    step = (signals[..., 1:]-signals[..., :-1]).abs().square().mean(-1)
    power = q.eq.power(signals).clamp_min(1e-7)
    innovation = q.eq.power(endpoints-y[:, None]) / power[:, :1]
    cross_term = (endpoints * y[:, None].conj()).mean(-1) / (power[:, 1:]*power[:, :1]).sqrt()
    frame_power = q.eq.power(signals.unflatten(-1, (8, -1)))
    fluctuation = frame_power.std(-1, unbiased=False)/power
    spectrum = torch.fft.fft(y, norm="ortho").abs().square().unflatten(-1, (16, -1)).mean(-1)
    spectrum = (spectrum/power[:, :1]).log1p()
    difference = q.eq.power(endpoints[:, 0]-endpoints[:, 1]) / power[:, 0]
    return torch.cat((power[:, 1:].log()-power[:, :1].log(), (step/power).log1p(), innovation.log1p(), cross_term.real,
                      cross_term.imag, fluctuation.log1p(), difference[:, None].log1p(), spectrum), 1)


@torch.no_grad()
def guard_features(project, side, paths, bank, rows, batch):
    views = []
    for signals in q.prior.prev.source_views(project, side, bank, rows):
        pieces = []
        for x in signals.split(batch):
            y = x.cuda()
            end, _ = paths(y)
            pieces.append(reference_features(y, end).cpu())
        views.append(torch.cat(pieces))
    return views


def train_guard(training, calibration, side):
    features = torch.cat(training).cuda()
    center = features.mean(0)
    scale = features.std(0, unbiased=False).clamp_min(.015)
    fit = ((features-center)/scale).clamp(-9., 9.)
    labels = (torch.arange(len(features), device=features.device) < len(training[0])).float()
    net = nn.Sequential(nn.Linear(features.shape[-1], 32), nn.SiLU(), nn.Linear(32, 1)).cuda()
    generator = torch.Generator().manual_seed(SEED + 44)
    optimizer = torch.optim.AdamW(net.parameters(), lr=.0007, weight_decay=.015)
    for _ in range(GUARD_STEPS):
        index = torch.randint(len(fit), (96,), generator=generator)
        score = net(fit[index])[:, 0]
        loss = F.binary_cross_entropy_with_logits(score, labels[index])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    net = net.eval().requires_grad_(False)
    with torch.no_grad():
        scores = [net(((x.cuda()-center)/scale).clamp(-9., 9.))[:, 0].cpu() for x in calibration]
        disturbance = torch.cat(scores[1:])
        if not bool(loss.isfinite() and disturbance.isfinite().all()):
            raise ValueError("Nonfinite independent reference guard")
        limits = torch.stack((disturbance.max()+.001, disturbance.quantile(.997)))
    good = [(int((scores[0]>=v).sum()), int((disturbance>=v).sum())) for v in limits]
    print(f"{TAG}_GUARD_FIT", side, len(training[0]), len(calibration[0]), good, flush=True)
    return (net, center, scale, limits), good


def read_pair_parent(project, side, parent, threshold, cut):
    data = torch.load(project/"runs"/PARENT/side/"paired-targets.pt", map_location="cpu", weights_only=True)
    if (data["side"] != side or data["parent"] != endpoint.PARENT or data["dose"] != DOSE or
            tuple(data["options"]) != targets.OPTIONS or not torch.equal(data["threshold"], threshold) or
            not torch.equal(data["clean_cut"], cut)):
        raise ValueError("Paired source parent or fixed thresholds differ")
    model = targets.models_for(parent)
    model.load_state_dict(data["adapter"], strict=True)
    return model.eval().requires_grad_(False)


@torch.no_grad()
def observe(y, modules, state, paired):
    reference, old, history, source, trust, precision = modules
    base, old_native, previous, supervised = native.trace_variants(state[0], y, (reference, old, history, source))
    end, middle = base
    paths = state[0]
    refs, menu, _, _, support, a, cl = q.observe(y, lambda _: (end[:, 0], middle[:, 0]), *state[1:])
    ref = refs[:, 1]
    width = ref.shape[-1] // support.shape[1]
    d, g = axis.stage_pair(old_native, width)
    hd, hg = axis.stage_pair(previous, width)
    sd, sg = axis.stage_pair(supervised, width)
    w = marginal.weighted
    direct = w(d, g)
    regions = patch.quarters(support.shape[1], y.device)
    first, last = patch.replace_local(direct, w(hd, hg), regions[[0, 3]]).unbind(1)
    source_first = patch.replace_local(direct, w(sd, sg), regions[:1]).squeeze(1)
    split = (menu[:, (2, 0, 1)] - ref[:, None]).unflatten(-1, (-1, width))
    (orig, _), (stage, valid) = mix.stage_basis(y, ref, end, middle, width)
    f, fg, gram, grad, _ = mix.features(y, ref, stage, valid)
    pair, _ = mix.branch_proposals(orig, stage, (f, fg, gram, grad), paired)

    observed, mid, rot, rms, innovation = native.gain_input(paths, y)
    tiles = observed.reshape(-1, 256) if y.shape[-1] != 256 else y
    ins = native.dura_input(paths.dura, tiles)
    bands = precision_blocks(precision(precision_features(observed, mid, innovation)))
    solve = partial(weighted_cg, bands=bands)

    def run_late(model, solver=None):
        endpoint = native.dura_branch(paths.dura, tiles, *ins, late=model, late_solver=solver)
        return native.pack_dura(y, endpoint, observed, rot, rms)[-1].unflatten(-1, (-1, width))

    plain_old = old_native[0][:, 2, 0].unflatten(-1, (-1, width))
    plain = d + (run_late(trust) - plain_old)
    weighted = d + (run_late(trust, solve) - plain_old)
    old_weighted = d + (run_late(old["dura_late"], solve) - plain_old)

    def switch(option, region=None, angle=None):
        da, ga = option
        if region is not None:
            da, ga = torch.where(region[:, None], da, d), torch.where(region[:, None], ga, g)
        if angle is not None:
            da, ga = turn.turn(d, da, angle), turn.turn(g, ga, angle)
        return da, ga

    constructions = ((plain, g, d, g, plain, g), (plain, sg, d, sg, plain, g),
        (weighted, g, old_weighted, g, plain, g), (weighted, sg, old_weighted, sg, plain, g),
        (weighted, sg, old_weighted, sg, plain, g), (weighted, sg, old_weighted, sg, plain, g))
    variants, counterfactual = [], []
    for i, (da, ga, d_revert, g_keep, dw_revert, g_revert) in enumerate(constructions):
        options = dict(region=regions[0]) if i == 4 else dict(angle=.35) if i == 5 else {}
        add_d, add_g = switch((da, ga), **options)
        keep_g = switch((d_revert, g_keep), **options)
        keep_d = switch((dw_revert, g_revert), **options)
        # Removing the gain branch also removes its precision operator; the DURA-only arm uses the plain late solve.
        pure_d, _ = switch((plain, g), **options)
        variants.append(torch.stack((w(add_d, add_g)[:, 0], pure_d, add_g), 1))
        counterfactual.extend((w(*keep_g)[:, 0], w(*keep_d)[:, 0]))
    candidates = (direct, split, pair[:, (3, 4, 5)], first, last, source_first, *variants)
    fields = torch.cat((torch.stack(candidates, 1).flatten(1, 2), torch.stack(counterfactual, 1), direct[:, :1]), 1)
    wave, support, _ = component.render(y, ref, fields[:, None], support)
    difference = torch.stack((1-cross.alignment(weighted, d), 1-cross.alignment(sg, g)), 1)
    rotation = (difference * support[:, None]).sum(-1)/support.sum(-1, keepdim=True).clamp_min(1)
    return refs, wave[:, 0], support, a[:, 1], cl, rotation


@torch.no_grad()
def collect(project, side, modules, state, paired, reader, bank, rows, batch, threshold, clean, raw_guard, extra):
    ids = bank["clean"][rows.tolist()]
    pseudo = torch.cat([reader(x.cuda()).argmax(1) for x in ids.split(batch)])
    comp, amp, dose, cap = q.compact.teacher(project, side)
    net, center, scale, limits = extra
    views = []
    for view, received in enumerate(q.prior.prev.source_views(project, side, bank, rows)):
        items = []
        for i in range(0, len(rows), batch):
            y = received[i:i+batch].cuda()
            refs, wave, support, value, score, rotation = observe(y, modules, state, paired)
            control = refs[:, 2 if side == "wisig" else 3]
            fixed = q.compact.forward(comp, amp, dose, cap, y)
            iq = torch.cat((wave, torch.stack((y, refs[:, 1], control, fixed), 1)), 1)
            logits = q.study.classified(reader, iq, batch, q.dual.identity.CLASSES_PER_SIDE[side])
            independent = net(((reference_features(y, refs[:, 2:])-center)/scale).clamp(-9., 9.))[:, 0]
            hits = logits.argmax(2) == pseudo[i:i+len(y), None]
            items.append(tuple(v.cpu() for v in (hits, support, value, score, rotation, independent)))
        *data, independent = (torch.cat(v) for v in zip(*items, strict=True))
        mask = tuple((name, independent >= limit) for name, limit in zip(EXTRA_GUARDS, limits, strict=True))
        views.append(targets.assess(data, threshold, clean, raw_guard, legacy=LEGACY, upgrades=UPGRADES,
                                    alternate_parent=None, additional_guards=mask))
        print(f"{TAG}_HELD", side, view, len(rows), flush=True)
    return views


def late_objective(y, first, final, target, base_first, base_final, clean, *, early, side):
    return targets.delay_loss(y, final, target, base_final, clean)


def run(project, side, out, batch):
    start = time.perf_counter()
    paths, selector = q.prior.source_parent(project, side)
    reader = q.dual.identity.reader(project, side)
    q.study.smoke(paths, selector, reader, side)
    state = (paths, selector, q.ratio.adoption.load_rank(project, side), q.ratio.residual.fixed.robust.frozen_raw(project, side),
             q.ratio.load_paths(project, side), q.m.frozen_gates(project, side), q.cg.cross.previous.cutoff(project, side))
    reference, paired, threshold, cut = route.parent_models(project, side)
    old = endpoint.load_parent(project, side, threshold, cut)
    history = axis.load_patch(project, side, old, threshold, cut)
    source = read_pair_parent(project, side, old, threshold, cut)
    raw_guard = targets.frozen_guard(project, side)
    torch.manual_seed(SEED)
    trust = LateTrust(old["dura_late"], source["dura_late"]).cuda()
    with torch.no_grad():
        y = torch.randn(2, 256 if side == "wisig" else 8192, dtype=torch.complex64, device="cuda")
        dummy_weight = SpectralPrecision().cuda().eval()
        refs, wave, _, _, _, angular = observe(y, (reference, old, history, source, trust, dummy_weight), state, paired)
        torch.testing.assert_close(refs[:, 1], endpoint.common_reference(y, paths, selector), rtol=3e-5, atol=3e-6)
        original_ends, _ = paths(y)
        torch.testing.assert_close(reference_features(y, refs[:, 2:]), reference_features(y, original_ends), rtol=5e-4, atol=2e-5)
        j = 3 * len(LEGACY)
        torch.testing.assert_close(wave[:, 0], wave[:, j], rtol=4e-5, atol=7e-6)
        torch.testing.assert_close(wave[:, 0], wave[:, j+6], rtol=4e-5, atol=7e-6)
        if not bool(angular.isfinite().all()) or wave.shape[1] != 3*len(OPTIONS)+2*len(UPGRADES)+1:
            raise ValueError("Invalid real checkpoint weighted-CG smoke")
    print(f"{TAG}_REAL_CHECKPOINT_NO_QUERY_PASS", side, flush=True)
    excluded = tuple(((450, 450), p) for p in (marginal.SEED, patch.SEED, axis.SEED, cross.SEED, targets.SEED))
    bank, branch, _, _, tune, held, panels = marginal.source_roles(project, side, seed=SEED, extra_exclusions=excluded)
    cache = native.fit_cache(project, side, paths, bank, branch, batch)
    logs = native.train(paths, nn.ModuleDict({"dura_late": trust}), cache, side, objective=late_objective,
                        steps=STAGE_STEPS, seed=SEED, lr=.00024, control=old)
    trust.eval().requires_grad_(False)
    precision, precision_log = train_precision(paths, side, cache)
    del cache
    extra, calibration = train_guard(guard_features(project, side, paths, bank, branch, batch),
                                     guard_features(project, side, paths, bank, tune, batch), side)
    g, center, scale, limits = extra
    q.compact.save(out/"weighted-measurement.pt", dict(side=side, parent=PARENT, late=trust.state_dict(),
        precision=precision.state_dict(), guard=g.state_dict(), center=center, scale=scale, limits=limits,
        dose=DOSE, options=OPTIONS, threshold=threshold, clean_cut=cut))
    modules = reference, old, history, source, trust, precision
    results = [collect(project, side, modules, state, paired, reader, held, rows, batch, threshold, cut, raw_guard, extra)
               for rows in panels]
    q.dual.bench.write_json(out/"source-u.json", dict(side=side, branch_fit=len(branch), guard_tune=len(tune),
        hold=[len(r) for r in panels], dose=DOSE, readouts=OPTIONS, guards=raw_guard.tolist(), extra_guard=limits.tolist(),
        extra_guard_calibration=calibration, panels=results, traces=logs, precision_trace=precision_log,
        elapsed_seconds=time.perf_counter()-start,
        claim="Own-side source-U paired late and precision fit, independently calibrated raw fallback; no selector fit."))
    print(f"{TAG}_U_COMPLETE", side, flush=True)


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("phase", choices=("scan",))
    args.add_argument("side", choices=("wisig", "lora"))
    args.add_argument("project", type=Path)
    args.add_argument("run", type=Path)
    parsed = args.parse_args()
    out = parsed.run/parsed.side
    if any((out/f).exists() for f in ("weighted-measurement.pt", "source-u.json")):
        raise FileExistsError("Weighted measurement output already exists")
    run(parsed.project, parsed.side, out, 24 if parsed.side == "wisig" else 8)
