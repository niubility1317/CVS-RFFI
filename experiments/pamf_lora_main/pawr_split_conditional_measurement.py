"""Estimate additive interference and its remaining covariance for one late CG update."""

import argparse
from pathlib import Path
import time

import torch
from torch import nn
from torch.nn import functional as F

from . import pawr_split_anchored_turn as turn
from . import pawr_split_weighted_measurement as previous


axis, endpoint, component, q, native = previous.axis, previous.endpoint, previous.component, previous.q, previous.native
marginal, patch, mix, route = previous.marginal, previous.patch, previous.mix, previous.route
targets, cross, DOSE = previous.targets, previous.cross, previous.DOSE
SEED, MEAN_STEPS, TRUST_STEPS = 2026121873, 1950, 1100
PARENT = "20261212-phase1-pawr-weighted-measurement-lora-wisig-s2026121863-r01"
TAG = "PAWR_CONDITIONAL_MEASUREMENT"
LEGACY = ("direct_a", "paired", "prior_last", "paired_target_first", "prior_precision")
FIXED = ("neither", "mean", "precision", "joint", "reverse_mean")
ADAPTED = ("trust_mean", "trust_precision", "trust_joint", "trust_first", "trust_turn", "trust_paired_first")
OPTIONS = (*LEGACY, *FIXED, *ADAPTED)
FULL_SCALE = ("mean", "precision", "joint", "trust_joint")
CONTRASTS = {
    "mean_vs_neither": ("mean", "neither"),
    "mean_with_precision": ("joint", "precision"),
    "precision_vs_neither": ("precision", "neither"),
    "precision_with_mean": ("joint", "mean"),
    "trust_vs_joint": ("trust_joint", "joint"),
    "trust_mean_with_precision": ("trust_joint", "trust_precision"),
    "trust_precision_with_mean": ("trust_joint", "trust_mean"),
    "first_vs_1853": ("trust_paired_first", "paired_target_first"),
}


class ConditionalMeasurement(nn.Module):
    """Predict a complex noise mean and positive relative precision in eight gain frames."""

    def __init__(self):
        super().__init__()
        self.stem = nn.Conv1d(12, 48, 5, padding=2, padding_mode="circular")
        self.blocks = nn.ModuleList(nn.Conv1d(48, 48, 5, padding=2*d, dilation=d, padding_mode="circular")
                                    for d in (1, 3, 6))
        self.mean = nn.Conv1d(48, 5, 1)
        self.precision = nn.Conv1d(48, 1, 1)
        for module in (self.mean, self.precision):
            nn.init.zeros_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(self, observed, gain):
        y, x = (torch.fft.fft(v, norm="ortho") for v in (observed, gain))
        residual = y - x
        peers = cross.other_mean(y, 1)
        peer_energy = cross.other_mean(y.abs().square(), 1)
        coherence = peers.abs().square() / (peer_energy + 1e-6)
        background = torch.minimum(coherence, torch.ones_like(coherence)) * peers
        in_phase = (x*y.conj()).real / (1. + x.abs()*y.abs())
        base = native.spectral_features(y, x, residual, in_phase)
        relative = y * peers.conj() / (1.+y.abs()*peers.abs())
        extra = torch.stack((coherence, relative.real, relative.imag, (y - background).abs().log1p()), 2)
        hidden = F.silu(self.stem(torch.cat((base, extra), 2).flatten(0, 1)))
        for block in self.blocks:
            hidden = hidden + .45 * F.silu(block(hidden))
        a, b, c, d, e = self.mean(hidden).tanh().unflatten(0, y.shape[:2]).unbind(2)
        estimate = (torch.complex(.56*a, .30*b)*y + torch.complex(.8*c, .42*d)*residual
                    + .5*e*(y-background))
        noise = torch.fft.ifft(estimate, norm="ortho")
        # Scale the whole complex estimate to keep its phase and time support.
        power = q.eq.power(noise)
        bound = (.48 / power.clamp_min(1e-8).sqrt()).clamp_max(1.)
        noise = noise * bound[..., None]
        logw = self.precision(hidden).squeeze(1).unflatten(0, y.shape[:2]).tanh()
        return noise, .48*(logw-logw.mean(-1, keepdim=True))


def synthetic_pair(x, seed, view):
    """Two known independent additions to exactly one common synthetic receive response."""
    observed, parts = component.synthetic_components(x, seed, view)
    signal = observed + parts[:, 1]
    rng = torch.Generator(device=x.device).manual_seed(seed+900_001)
    scale = q.eq.power(parts[:, 1]).clamp_min(1e-9).sqrt()
    tint = .62 * torch.rand((len(x), 1), generator=rng, device=x.device) - .25
    noises = []
    for _ in range(2):
        n = torch.randn(x.shape, device=x.device, dtype=x.dtype, generator=rng)
        n = n + tint * F.pad(n[:, :-1], (1, 0))
        noises.append(n * (scale / q.eq.power(n).clamp_min(1e-9).sqrt())[:, None])
    return signal, noises


def pack_cache(pieces):
    return tuple(torch.cat(v, 0) for v in zip(*pieces, strict=True))


@torch.no_grad()
def twin_cache(paths, bank, rows, side, batch):
    packets = bank["clean"][rows.tolist()]
    pieces = []
    for view in range(3):
        for i in range(0, len(packets), batch):
            x = packets[i:i+batch].cuda()
            if view:
                common, noises = synthetic_pair(x, SEED+10_000*view+i, view)
                y = torch.cat([common + n for n in noises])
                noise = torch.cat(noises)
            else:
                y, noise = x, torch.zeros_like(x)
            observed, mid, rot, rms, innovation = native.gain_input(paths, y)
            _, gain = native.gain_branch(observed, mid, innovation)
            label = noise.reshape_as(observed) * rot.conj() / rms
            clean = torch.full((len(y),), view == 0, device=y.device)
            pieces.append(tuple(v.cpu() for v in (observed, gain, label, clean)))
        print(f"{TAG}_TWIN_CACHE", side, view, len(rows), flush=True)
    return pack_cache(pieces)


def noise_loss(estimate, logw, label, clean):
    remaining = estimate - label
    level = q.eq.power(label).clamp_min(.0025)
    observed_error = q.eq.power(remaining) / level
    direction = mix.correlations(component.local_unit(estimate, .025), component.local_unit(label, .025))
    active = (~clean)[:, None].expand_as(direction).float()
    signed_loss = targets.mean_active(observed_error + .14*(1.-direction), active)
    # Use the residual after subtraction. Stopping its gradient keeps calibration separate from the mean.
    power = targets.smooth_band(torch.fft.fft(remaining.detach(), norm="ortho").abs().square())
    p = power / power.mean(-1, keepdim=True).clamp_min(1e-7)
    variance_loss = targets.mean_active((p*logw.exp()-logw).mean(-1), active)
    preservation = ((q.eq.power(estimate)+.02*logw.square().mean(-1))*clean[:, None]).mean()
    return signed_loss + .24*variance_loss + .025*logw.square().mean() + 8.*preservation


def fit_gain(model, cache, side):
    generator = torch.Generator().manual_seed(SEED+11)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0005, weight_decay=.01)
    log = []
    for step in range(1, MEAN_STEPS+1):
        rows = torch.randint(len(cache[0]), (18,), generator=generator)
        observed, gain, target, clean = (x[rows].cuda() for x in cache)
        estimate, logw = model(observed, gain)
        loss = noise_loss(estimate, logw, target, clean)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
        if step in (1, 500, 1000, 1500, MEAN_STEPS):
            if not bool(loss.isfinite()):
                raise ValueError("Nonfinite conditional gain loss")
            log.append(float(loss.detach()))
            print(f"{TAG}_MEAN", side, step, log[-1], flush=True)
    model.eval().requires_grad_(False)
    return log


def gain_measurements(y, paths, gain_model):
    observed, mid, rot, rms, innovation = native.gain_input(paths, y)
    _, gain = native.gain_branch(observed, mid, innovation)
    estimate, logw = gain_model(observed, gain)
    raw_estimate = (estimate * rot * rms).flatten(-2)
    if y.shape[-1] == 256:
        tiles, mean = y, raw_estimate
    else:
        tiles, mean = observed.reshape(-1, 256), estimate.reshape(-1, 256)
        logw = logw.unflatten(-1, (256, -1)).mean(-1)
    return (observed, mid, rot, rms, innovation), tiles, mean, previous.precision_blocks(logw), raw_estimate


class ResponseTrust(nn.Module):
    """Learn how much of each measured correction to use before the late CG step."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(nn.Linear(9, 40), nn.SiLU(), nn.Linear(40, 24), nn.SiLU())
        self.out = nn.Linear(48, 2)
        nn.init.zeros_(self.out.weight)
        nn.init.constant_(self.out.bias, -1.4)

    def forward(self, current, measurement, variance, mean, bands):
        x, r, noise = (v.unflatten(-1, (8, 32)) for v in (current, measurement, mean))
        scale = q.eq.power(x).clamp_min(1e-7).sqrt()
        power_r = q.eq.power(r).clamp_min(1e-9).sqrt()
        power_n = q.eq.power(noise).clamp_min(1e-9).sqrt()
        coef = (r*noise.conj()).mean(-1) / (power_n*power_r)
        projected = (x.conj()*noise).mean(-1) / (power_n*scale)
        logw = bands.log()
        dispersion = logw.square().mean(-1).sqrt().expand_as(scale)
        values = torch.stack(((power_r/scale).log1p(), (power_n/scale).log1p(), (power_n/power_r).log1p(),
                              coef.real, coef.imag, projected.real, projected.imag, dispersion,
                              variance.clamp_min(1e-10).log().expand_as(scale)/10.), -1)
        z = self.features(values)
        confidence = self.out(torch.cat((z, cross.other_mean(z, 1)), -1)).sigmoid()
        alpha = confidence[..., 0].repeat_interleave(32, -1)
        beta = confidence[..., 1]
        if bands.shape[1] == 1:
            beta = beta.mean(1, keepdim=True)
        return alpha, beta[..., None]


def solve(action, prior, current, variance, measurement, shift, *, mean, bands, trust, mode):
    if trust is not None:
        alpha, beta = trust(current, measurement, variance, mean, bands)
        mean = mean * alpha
        bands = (beta*bands.log()).exp()
    if mode == "reverse_mean":
        mean = -mean
    if mode == "precision":
        mean = torch.zeros_like(mean)
    if mode in ("mean", "reverse_mean"):
        bands = torch.ones_like(bands)
    return previous.weighted_cg(action, prior, current, variance, measurement-mean, shift, bands=bands)


@torch.no_grad()
def equation_cache(project, side, paths, bank, rows, batch, old_late, gain_model):
    pieces = []
    for view, signals in enumerate(q.prior.prev.source_views(project, side, bank, rows)):
        for i in range(0, len(rows), batch):
            y = signals[i:i+batch].cuda()
            clean = bank["clean"][rows[i:i+len(y)].tolist()].cuda()
            frames, tiles, mean, bands, _ = gain_measurements(y, paths, gain_model)
            observed, _, rot, rms, _ = frames
            target = clean if y.shape[-1] == 256 else (clean.reshape_as(observed)*rot.conj()/rms).reshape(-1, 256)
            target = native.net.aligned_reference(tiles[:, None], target).squeeze(1)
            inputs = native.dura_input(paths.dura, tiles)
            def store_equation(action, prior, current, variance, measurement, shift):
                from experiments.pamf_r65_inference.program import reused_map
                base = reused_map(action, prior, current, variance, action.adjoint(measurement),
                                  precision_shift=shift, measurement_innovation=measurement)
                want, quality = mix.local.align_pair(target, base, 32)
                flags = torch.full((len(base),), view == 0, dtype=torch.bool, device=base.device)
                values = (action.kernel, action.main, action.image, prior, current, variance, measurement, shift,
                          mean, bands, base, want, quality, flags)
                pieces.append(tuple(v.cpu() for v in values))
                return base
            native.dura_branch(paths.dura, tiles, *inputs, late=old_late, late_solver=store_equation)
        print(f"{TAG}_CG_CACHE", side, view, len(rows), flush=True)
    return pack_cache(pieces)


def fit_trust(model, data, side):
    from experiments.pamf_r46_cuda_graph.program import StaticAction

    optimizer = torch.optim.AdamW(model.parameters(), lr=.00055, weight_decay=.02)
    generator = torch.Generator().manual_seed(SEED+23)
    log = []
    for step in range(1, TRUST_STEPS+1):
        rows = torch.randint(len(data[0]), (96,), generator=generator)
        kernel, main, image, prior, current, variance, measurement, shift, mean, bands, base, goal, quality, clean = (
            x[rows].cuda() for x in data)
        action = StaticAction(kernel, main, image)
        out = solve(action, prior, current, variance, measurement, shift, mean=mean, bands=bands,
                    trust=model, mode="joint")
        before, after = (v.unflatten(-1, (8, 32)) for v in (base, out))
        norm = q.eq.power(before).clamp_min(1e-7)
        difference = q.eq.power(after-goal) - q.eq.power(before-goal)
        reliable = ((quality-.25)/.55).clamp(0., 1.)*(~clean[:, None])
        loss = targets.mean_active((difference + 2.*difference.relu())/norm, reliable)
        trust = (q.eq.power(after-before)/norm * torch.where(clean[:, None], 20., .10)).mean()
        loss = 100.*(loss + trust)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
        if step in (1, 400, 800, TRUST_STEPS):
            if not bool(loss.isfinite()):
                raise ValueError("Nonfinite learned measurement adaptation")
            log.append(float(loss.detach()))
            print(f"{TAG}_TRUST", side, step, log[-1], flush=True)
    model.eval().requires_grad_(False)
    return log


def load_measurement_parent(project, side, old, source, threshold, cut):
    saved = torch.load(project/"runs"/PARENT/side/"weighted-measurement.pt", map_location="cpu", weights_only=True)
    if (saved["side"] != side or saved["parent"] != previous.PARENT or saved["dose"] != DOSE
            or tuple(saved["options"]) != previous.OPTIONS or not torch.equal(saved["threshold"], threshold)
            or not torch.equal(saved["clean_cut"], cut)):
        raise ValueError("Late-CG control differs from registered same-domain evidence")
    late = previous.LateTrust(old["dura_late"], source["dura_late"]).cuda()
    precision = previous.SpectralPrecision().cuda()
    late.load_state_dict(saved["late"], strict=True)
    precision.load_state_dict(saved["precision"], strict=True)
    return late.eval().requires_grad_(False), precision.eval().requires_grad_(False)


def direction_menu(d, g, sd, sg, change, first_mask):
    """Keep every gain-derived edit, including the trace used inside CG, out of D-only controls."""
    pure = d + change["neither"]
    axes, pure_gain, pure_dura = [], [], []
    first = first_mask[:, None]
    for name in (*FIXED, *ADAPTED):
        direction = d + change.get(name, change["trust_joint"])
        original_d, gain = pure, g
        if name == "trust_first":
            direction = torch.where(first, direction, pure)
        elif name == "trust_turn":
            direction = turn.turn(pure, direction, .35)
        elif name == "trust_paired_first":
            # Insert the same new mean/precision solve into the previous first-region waveform.
            original_d = torch.where(first, sd, d)
            gain = torch.where(first, sg, g)
            direction = torch.where(first, sd + change["trust_joint"] - change["neither"], d)
        axes.append(marginal.weighted(direction, gain)[:, 0])
        pure_dura.append(original_d)
        pure_gain.append(gain)
    return torch.stack((torch.stack(axes, 1), torch.stack(pure_dura, 1), torch.stack(pure_gain, 1)), 2)


@torch.no_grad()
def observe(y, modules, state, paired, *, return_basis=False):
    reference, old, history, source, late, old_precision, gain_model, trust = modules
    base, prior, patches, trained = native.trace_variants(state[0], y, (reference, old, history, source))
    end, mid = base
    refs, _, _, _, support, score, clean = q.observe(y, lambda _: (end[:, 0], mid[:, 0]), *state[1:])
    ref = refs[:, 1]
    width = ref.shape[-1] // support.shape[1]
    d, g = axis.stage_pair(prior, width)
    hd, hg = axis.stage_pair(patches, width)
    sd, sg = axis.stage_pair(trained, width)
    regions = patch.quarters(support.shape[1], y.device)
    direct = marginal.weighted(d, g)
    old_last = patch.replace_local(direct, marginal.weighted(hd, hg), regions[3:4]).squeeze(1)
    prior_first = patch.replace_local(direct, marginal.weighted(sd, sg), regions[:1]).squeeze(1)
    (orig, _), (stage, valid) = mix.stage_basis(y, ref, end, mid, width)
    features, fg, gram, gradient, _ = mix.features(y, ref, stage, valid)
    pair, _ = mix.branch_proposals(orig, stage, (features, fg, gram, gradient), paired)

    paths = state[0]
    frames, tiles, mean, bands, raw_mean = gain_measurements(y, paths, gain_model)
    obs, g_mid, rotation, rms, innovation = frames
    coarse, channel, variance = native.dura_input(paths.dura, tiles)
    old_bands = previous.precision_blocks(old_precision(previous.precision_features(obs, g_mid, innovation)))
    changes = {}
    alpha_beta = []
    # Cache the shared first solve and second-stage prior. Change only the measurement terms.
    def compare_updates(action, proposal, current, var, residual, shift):
        from experiments.pamf_r65_inference.program import reused_map

        plain = reused_map(action, proposal, current, var, action.adjoint(residual),
                           precision_shift=shift, measurement_innovation=residual)
        original = prior[0][:, 2, 0]
        def store_change(name, value):
            result = native.pack_dura(y, (value,), obs, rotation, rms)[0]
            changes[name] = (result-original).unflatten(-1, (-1, width))
        store_change("neither", plain)
        if return_basis:
            # DURA-only sensitivity to shrinking its own measurement innovation.
            shorter = reused_map(action, proposal, current, var, action.adjoint(.75*residual),
                                 precision_shift=shift, measurement_innovation=.75*residual)
            store_change("shrink", shorter)
        store_change("prior_precision", previous.weighted_cg(action, proposal, current, var, residual, shift, bands=old_bands))
        alpha, beta = trust(current, residual, var, mean, bands)
        alpha_beta.extend((alpha.reshape(len(y), -1).mean(1), beta.reshape(len(y), -1).mean(1)))
        for name in (*FIXED[1:], *ADAPTED[:3]):
            adapt = name.startswith("trust_")
            result = solve(action, proposal, current, var, residual, shift, mean=mean, bands=bands,
                           trust=trust if adapt else None, mode=name.removeprefix("trust_"))
            store_change(name, result)
        return plain
    native.dura_branch(paths.dura, tiles, coarse, channel, variance, late=late, late_solver=compare_updates)
    prior_precision = marginal.weighted(d+changes["prior_precision"], g)
    prior_precision[:, 1] = d+changes["neither"]
    old_fields = torch.stack((direct, pair[:, (3, 4, 5)], old_last, prior_first, prior_precision), 1)
    new_fields = direction_menu(d, g, sd, sg, changes, regions[0])
    wave, common, _ = component.render(y, ref, torch.cat((old_fields, new_fields), 1), support)
    # Unnormalised sensitivity audit for the physical output at its own model-predicted scale.
    physical = torch.stack([changes[k] - changes["neither"] for k in FULL_SCALE], 1)
    cap = q.eq.AMP_CAP*ref.unflatten(-1, (-1, width)).abs() + 1e-8
    ratio = (cap[:, None]/physical.abs().clamp_min(1e-9)).amin(-1).clamp_max(1.)
    extra = (physical*ratio[..., None]*common[:, None, :, None]).flatten(-2)
    exact_scale = ref[:, None] + extra
    relative = q.eq.power(extra).sqrt() / q.eq.power(y).clamp_min(1e-7).sqrt()[:, None]
    # Diagnostics only: predicted noise, trust factors and natural-scale output use no clean information.
    result = refs, wave, exact_scale, relative, common, score[:, 1], clean, raw_mean, torch.stack(alpha_beta, 1)
    if return_basis:
        return result, (d, changes["shrink"] - changes["neither"], g, -raw_mean.unflatten(-1, (-1, width)))
    return result


def measure_noise(y, actual, estimate):
    level = q.eq.power(y).clamp_min(1e-9)
    noise = q.eq.power(actual)
    power = q.eq.power(estimate)
    floor = (1e-10*level).clamp_min(1e-13)
    inner = (estimate*actual.conj()).real.mean(-1)
    active = noise > floor
    support = noise.clamp_min(floor)
    projection = inner / support
    cosine = inner / (support*power.clamp_min(floor)).sqrt()
    orthogonal = q.eq.power(estimate-projection[:, None]*actual) / support
    reduction = (2*inner-power)/support
    valid = lambda v: torch.where(active, v, 0.)
    return torch.stack((active.float(), valid(cosine), valid(projection), valid(orthogonal),
                        valid(reduction), (power/level).sqrt()), 1)


def summarize(hit, support, score, clean, diagnostic, confidence, relative, threshold, cut):
    common = support.any(1)
    count = 3 * len(OPTIONS)
    joint, dura, gain = hit[:, :count].unflatten(1, (len(OPTIONS), 3)).unbind(2)
    physical = hit[:, count:count+len(FULL_SCALE)]
    raw, ref, baseline, pawr = hit[:, -4:].T
    fallback = torch.where(clean >= cut, raw, ref)
    all_rows = torch.ones_like(common)
    cmp = q.ratio.residual.fixed.robust.compare
    known = joint[:, :len(LEGACY)]
    unknown = joint[:, len(LEGACY):]
    stats = dict(rows=len(hit), native=int(baseline.sum()), pawr=int(pawr.sum()), ref=int(ref.sum()),
                 support=int(common.sum()), windows=int(support.sum()), coverage={},
                 noise_sum=diagnostic.double().sum(0).tolist(), confidence=confidence.mean(0).tolist())
    for i, rate in enumerate(targets.RATES):
        page = stats["coverage"][str(rate)] = {}
        for mode, write in (("fixed", common & (score > threshold[i])), ("matched", q.stage.ranked_write(common, score, rate))):
            novel = write & ~ref & ~known.any(1) & unknown.any(1)
            old = joint[:, 0]
            row = page[mode] = dict(writes=int(write.sum()), novel=int(novel.sum()), options={}, effects={}, natural={},
                                    possible=int((write & ~old & joint.any(1)).sum()))
            for j, name in enumerate(OPTIONS):
                current = joint[:, j]
                result = torch.where(write, current, fallback)
                row["options"][name] = dict(vs_native=cmp(result, baseline, all_rows), vs_pawr=cmp(result, pawr, all_rows),
                    vs_direct=cmp(current, old, write), vs_ref=cmp(current, ref, write),
                    vs_gain=cmp(current, gain[:, j], write), vs_dura=cmp(current, dura[:, j], write),
                    joint_only=int((write & ~old & current & ~dura[:, j] & ~gain[:, j]).sum()))
            for name, (a, b) in CONTRASTS.items():
                row["effects"][name] = cmp(joint[:, OPTIONS.index(a)], joint[:, OPTIONS.index(b)], write)
            for j, name in enumerate(FULL_SCALE):
                out = torch.where(write, physical[:, j], fallback)
                row["natural"][name] = dict(vs_native=cmp(out, baseline, all_rows), vs_pawr=cmp(out, pawr, all_rows),
                    vs_ref=cmp(physical[:, j], ref, write), rms_sum=float(relative[write, j].sum()))
    return stats


@torch.no_grad()
def evaluate(project, side, bank, rows, modules, state, paired, reader, batch, threshold, cut):
    clean = bank["clean"][rows.tolist()]
    labels = torch.cat([reader(x.cuda()).argmax(1) for x in clean.split(batch)])
    comp, amp, dose, cap = q.compact.teacher(project, side)
    results = []
    for v, (received, noiseless, _) in enumerate(component.trace_views(project, side, bank, rows)):
        cache = []
        for i in range(0, len(rows), batch):
            y = received[i:i+batch].cuda()
            refs, wave, extra, relative, support, score, cl, mean, confidence = observe(y, modules, state, paired)
            fixed = q.compact.forward(comp, amp, dose, cap, y)
            native_iq = refs[:, 2 if side == "wisig" else 3]
            iq = torch.cat((wave.flatten(1, 2), extra, torch.stack((y, refs[:, 1], native_iq, fixed), 1)), 1)
            logits = q.study.classified(reader, iq, batch, q.dual.identity.CLASSES_PER_SIDE[side])
            hit = logits.argmax(2) == labels[i:i+len(y), None]
            # Compare to the held simulation trace only after every candidate and decision is fixed.
            diagnostic = measure_noise(y, y - noiseless[i:i+len(y)].cuda(), mean)
            if not bool(diagnostic.isfinite().all() and relative.isfinite().all() and logits.isfinite().all()):
                raise ValueError("Nonfinite held diagnostics or predictions")
            cache.append(tuple(z.cpu() for z in (hit, support, score, cl, diagnostic, confidence, relative)))
        results.append(summarize(*(torch.cat(v) for v in zip(*cache, strict=True)), threshold, cut))
        print(f"{TAG}_HELD", side, v, len(rows), flush=True)
    return results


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
    source = previous.read_pair_parent(project, side, old, threshold, cut)
    late, old_precision = load_measurement_parent(project, side, old, source, threshold, cut)
    torch.manual_seed(SEED)
    gain_model = ConditionalMeasurement().cuda()
    trust = ResponseTrust().cuda()
    modules = reference, old, history, source, late, old_precision, gain_model, trust
    with torch.no_grad():
        y = torch.randn(2, 256 if side == "wisig" else 8192, dtype=torch.complex64, device="cuda")
        refs, wave, extra, _, _, _, _, mean, _ = observe(y, modules, state, paired)
        torch.testing.assert_close(endpoint.common_reference(y, paths, selector), refs[:, 1], rtol=3e-5, atol=3e-6)
        torch.testing.assert_close(mean, torch.zeros_like(mean))
        torch.testing.assert_close(extra, refs[:, 1:2].expand_as(extra), rtol=4e-5, atol=7e-6)
        j = OPTIONS.index("neither")
        torch.testing.assert_close(wave[:, j+1:j+4], wave[:, j:j+1].expand(-1, 3, -1, -1), rtol=4e-5, atol=7e-6)
    print(f"{TAG}_REAL_CHECKPOINT_NO_QUERY_PASS", side, flush=True)
    excluded = tuple(((450, 450), p) for p in (marginal.SEED, patch.SEED, axis.SEED, cross.SEED, targets.SEED, previous.SEED))
    bank, branch, _, _, _, held, panels = marginal.source_roles(project, side, seed=SEED, extra_exclusions=excluded)
    twins = twin_cache(paths, bank, branch, side, batch)
    gain_log = fit_gain(gain_model, twins, side)
    del twins
    cache = equation_cache(project, side, paths, bank, branch, batch, late, gain_model)
    trust_log = fit_trust(trust, cache, side)
    del cache
    q.compact.save(out/"conditional-measurement.pt", dict(side=side, parent=PARENT, dose=DOSE, options=OPTIONS,
        mean_precision=gain_model.state_dict(), trust=trust.state_dict(), threshold=threshold, clean_cut=cut))
    results = [evaluate(project, side, held, rows, modules, state, paired, reader, batch, threshold, cut) for rows in panels]
    q.dual.bench.write_json(out/"source-u.json", dict(side=side, parent=PARENT, dose=DOSE, branch_fit=len(branch),
        hold=[len(r) for r in panels], readouts=OPTIONS, natural=FULL_SCALE, panels=results,
        noise_keys=("active", "cosine", "along", "orthogonal_power", "relative_mse_reduction", "rms"),
        mean_trace=gain_log, trust_trace=trust_log, elapsed_seconds=time.perf_counter()-start,
        claim="Single-side source-U paired mean/precision and adaptive late-CG response. Trace used only after held inference."))
    print(f"{TAG}_U_COMPLETE", side, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=("scan",))
    p.add_argument("side", choices=("wisig", "lora"))
    p.add_argument("project", type=Path)
    p.add_argument("run", type=Path)
    args = p.parse_args()
    out = args.run/args.side
    if any((out/f).exists() for f in ("conditional-measurement.pt", "source-u.json")):
        raise FileExistsError("Conditional measurement output already exists")
    run(args.project, args.side, out, 48 if args.side == "wisig" else 16)
