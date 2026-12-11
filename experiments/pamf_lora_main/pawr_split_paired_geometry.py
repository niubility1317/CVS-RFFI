"""Train shape-constrained native updates and compare their equal-dose branch contributions."""

import argparse
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import pawr_split_anchored_turn as turn


component, route, mix, native, q = turn.component, turn.route, turn.mix, turn.native, turn.q
DOSE, RATES = turn.DOSE, turn.RATES
SEED, STEPS = 2026121783, 950
OPTIONS = ("split", "paired", "component_a", "component_b", "local_a", "local_b",
           "context_a", "context_b", "inverse_a", "inverse_b", "observed")
REPLACEMENTS = ("local_a", "local_b", "context_a", "context_b")


class ShapePrior(nn.Module):
    """Build each CG prior increment from gain, phase and a local time shift."""

    def __init__(self, late, contextual):
        super().__init__()
        self.late = late
        self.contextual = contextual
        self.local = nn.Conv1d(11, 24, 7, padding=3)
        self.context = nn.Conv1d(24, 24, 5, dilation=3 if contextual else 1,
                                 padding=6 if contextual else 2)
        self.out = nn.Conv1d(24, 4, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, values):
        hidden = F.silu(self.local(values))
        gain, phase, delay, precision = self.out(F.silu(self.context(hidden) + hidden)).tanh().unbind(1)
        iq = values[:, 4:6]
        scale = iq.square().mean((1, 2), keepdim=True).clamp_min(1e-6).sqrt()
        iq = iq / scale
        left = F.pad(iq, (1, 0), mode="replicate")[..., :-1]
        right = F.pad(iq, (0, 1), mode="replicate")[..., 1:]
        rotated = torch.stack((-iq[:, 1], iq[:, 0]), 1)
        derivative = .5 * (right - left)
        if self.contextual:
            coefficients = torch.stack((gain, phase, delay), 1)
            slow = F.avg_pool1d(coefficients, 17, stride=1, padding=8, count_include_pad=False)
            gain, phase, delay = (.5 * (coefficients + slow)).unbind(1)
        correction = .44 * (gain[:, None] * iq + phase[:, None] * rotated + delay[:, None] * derivative)
        return torch.cat((correction, precision[:, None]), 1) if self.late else correction


class SpectralPrior(nn.Module):
    """Use spectral contrast and cross-frame agreement to constrain the gain edit."""

    def __init__(self, late, contextual):
        super().__init__()
        self.late = late
        self.contextual = contextual
        self.features = nn.Conv1d(10, 24, 5, padding=2, padding_mode="circular")
        self.context = nn.Conv1d(24, 24, 7, dilation=2 if contextual else 1,
                                 padding=6 if contextual else 3, padding_mode="circular")
        self.out = nn.Conv1d(24, 2 if late and contextual else 1, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, values):
        spectrum = values[:, 1:2]
        contrast = spectrum - F.avg_pool1d(F.pad(spectrum, (4, 4), mode="circular"), 9, stride=1)
        disagreement = values[:, 2:3] - values[:, 5:6]
        inputs = torch.cat((values, contrast, disagreement), 1)
        local = F.silu(self.features(inputs))
        out = self.out(F.silu(self.context(local) + local))
        protect = (.3 + .7 * torch.exp(-.8 * contrast.abs()))
        real = out[:, :1] * protect
        if not self.late:
            return real
        imag = .55 * out[:, 1:2] * disagreement.abs().tanh() if self.contextual else torch.zeros_like(real)
        return torch.cat((real, imag), 1)


def adapters(contextual):
    return nn.ModuleDict({f"{branch}_{kind}": layer(kind == "late", contextual)
                          for branch, layer in (("dura", ShapePrior), ("gain", SpectralPrior))
                          for kind in native.NAMES})


def signature(x):
    scale = q.eq.power(x).clamp_min(1e-7)
    lags = torch.stack([(x[..., lag:] * x[..., :-lag].conj()).mean(-1)
                        for lag in (1, 3, 7)], -1) / scale[..., None]
    fft = torch.fft.fft(x, norm="ortho").abs().square()
    bins = fft.unflatten(-1, (8, -1)).mean(-1) / scale[..., None]
    return lags, bins.log1p()


def paired_loss(y, first, final, target, base_first, base_final, clean, *, early, side):
    width = 32 if side == "wisig" else 128
    y, first, final, target, base_first, base_final = (v.reshape(len(y), -1) for v in
                                                      (y, first, final, target, base_first, base_final))
    rms = q.eq.power(y.unflatten(-1, (-1, width))).clamp_min(1e-7).sqrt()
    terms = ((base_first, first, .65), (base_final, final, .35)) if early else ((base_final, final, 1.),)
    loss = 0.
    for before, after, weight in terms:
        desired, quality = mix.local.align_pair(target, before, width)
        before = before.unflatten(-1, (-1, width)) / rms[..., None]
        after = after.unflatten(-1, (-1, width)) / rms[..., None]
        desired = desired / rms[..., None]
        delta = after - before
        direction = component.local_unit(delta, .018)
        probe = before + DOSE * direction
        need = (desired - before).detach()
        useful = ((quality - .15) / .65).clamp(0., 1.) * (~clean[:, None])
        wave = (-2. * mix.correlations(direction, need) + DOSE * q.eq.power(direction)).clamp(-3., 3.)
        lag, spectrum = signature(probe)
        target_lag, target_spectrum = signature(desired)
        lag_loss = (lag - target_lag).abs().square().mean(-1)
        spectral_loss = (spectrum - target_spectrum).square().mean(-1)
        shape = (lag_loss + .65 * spectral_loss) / DOSE
        paired = ((wave + .17 * shape) * useful).sum() / useful.sum().clamp_min(1.)
        trust = (q.eq.power(delta) * torch.where(clean[:, None], 65., 1.8)).mean()
        loss = loss + weight * (paired + trust)
    return loss


def receive_forward(x, h):
    return (q.cg.cross.delays(x) * h).sum(-1)


def inverse_transport(delta, h):
    """Take regularized residual-minimizing steps with the opposite-window response."""
    flat = delta.flatten(0, 1)
    h = h.repeat_interleave(delta.shape[1], 0)
    time = torch.linspace(-1., 1., flat.shape[-1], device=flat.device)
    left, centre, right = torch.stack((h[..., 0], h[..., 1] + time * h[..., 3], h[..., 2]), -1).abs().unbind(-1)
    row = (left + centre + right).amax(-1, keepdim=True)
    column = (F.pad(left[..., 1:], (0, 1)) + centre + F.pad(right[..., :-1], (1, 0))).amax(-1, keepdim=True)
    energy = (left.square() + centre.square() + right.square()).mean(-1, keepdim=True)
    damping = .14 * energy
    step = .85 / (row * column + damping).clamp_min(1e-7)
    out = step * q.cg.cross.adjoint(flat, h)
    for _ in range(2):
        error = flat - receive_forward(out, h)
        out = out + step * (q.cg.cross.adjoint(error, h) - damping * out)
    return out.reshape_as(delta)


def transfer(y, ref, h, width, traces, inverse=False):
    final, intermediate = traces
    early = intermediate[:, 1] - intermediate[:, 0]
    late = final[:, 2] - final[:, 0]
    if inverse:
        shape, noise = (inverse_transport(d, h).unflatten(-1, (-1, width)) for d in (early, late))
    else:
        shape, noise = (component.into_reference(d, y, ref, h, width, adjoint=True) for d in (early, late))
    return turn.pair_roles(shape, noise)


@torch.no_grad()
def observe(y, modules, state, paired):
    reference, previous, local, contextual = native.trace_variants(state[0], y, modules)
    end, middle = reference
    refs, menu, _, _, windows, a, clean = q.observe(y, lambda _: (end[:, 0], middle[:, 0]), *state[1:])
    ref = refs[:, 1]
    width = y.shape[-1] // windows.shape[-1]
    split = (menu[:, (2, 0, 1)] - ref[:, None]).unflatten(-1, (-1, width))
    (old, _), (new, usable) = mix.stage_basis(y, ref, end, middle, width)
    f, g, h, grad, _ = mix.features(y, ref, new, usable)
    continuous, _ = mix.branch_proposals(old, new, (f, g, h, grad), paired)
    h, residual, _ = q.cg.cross.crossfit(y, ref, width)
    old_a, old_b = transfer(y, ref, h, width, previous)
    local_a, local_b = transfer(y, ref, h, width, local)
    context_a, context_b = transfer(y, ref, h, width, contextual)
    inv_a, inv_b = transfer(y, ref, h, width, contextual, inverse=True)
    source = (split, continuous[:, (3, 4, 5)], old_a, old_b, local_a, local_b, context_a, context_b, inv_a, inv_b)
    selected = turn.local_turn(y, torch.stack(source, 1), h, residual)
    controls = [piece for prior, upgraded in ((old_a, local_a), (old_b, local_b),
                                               (old_a, context_a), (old_b, context_b))
                for piece in turn.component_controls(prior, upgraded)]
    duplicates = tuple(piece[:, None].expand(-1, 3, -1, -1) for piece in controls)
    wave, support, _ = component.render(y, ref, torch.stack((*source, selected, *duplicates), 1), windows)
    return refs, wave[:, :len(OPTIONS)], wave[:, len(OPTIONS):, 0], support, a[:, 1], clean


def source_roles(project, side):
    excluded = tuple(((450, 450), run_seed) for run_seed in
                     (mix.local.SEED, mix.SEED, route.SEED, component.SEED, turn.SEED))
    bank, fit, _, held, panels = native.partition_roles(project, side, hold_seed=SEED,
                                                       additional_exclusions=excluded)
    branch = fit[np.random.default_rng(native.SEED).permutation(len(fit))[:900]]
    return bank, branch, held, panels


def geometry(y, reference, waves, clean, support, write):
    """Count paired waveform, lag and spectral improvements on the actual written windows."""
    width = y.shape[-1] // support.shape[1]
    desired, quality = mix.local.align_pair(clean, reference, width)
    reference = reference.unflatten(-1, (-1, width))
    waves = waves.unflatten(-1, (-1, width))
    mask = support & write[:, None] & (quality >= .45)
    scale = q.eq.power(y.unflatten(-1, (-1, width))).clamp_min(1e-6)
    old_shape = signature(reference)
    target_shape = signature(desired)
    changed_shape = signature(waves)
    e0 = q.eq.power(reference - desired) / scale
    e1 = q.eq.power(waves - desired[:, None, None]) / scale[:, None, None]
    effects = [e0[:, None, None] - e1]
    for old, changed, expected in zip(old_shape, changed_shape, target_shape, strict=True):
        previous = (old - expected).abs().square().mean(-1)
        current = (changed - expected[:, None, None]).abs().square().mean(-1)
        effects.append(previous[:, None, None] - current)
    improvements = torch.stack(effects, -1).masked_fill(~mask[:, None, None, :, None], 0.)
    return int(mask.sum()), improvements.sum((0, 3)).double().cpu(), (improvements > 0).sum((0, 3)).cpu()


def summarize(hit, support, admission, raw_value, threshold, clean_cut):
    raw, ref, official, fixed = hit[:, :4].T
    boundary = 4 + 3 * len(OPTIONS)
    both, dura, gain = hit[:, 4:boundary].unflatten(1, (len(OPTIONS), 3)).unbind(2)
    control = hit[:, boundary:]
    eligible = support.any(1)
    everyone = torch.ones_like(eligible)
    fallback = torch.where(raw_value >= clean_cut, raw, ref)
    compare = q.ratio.residual.fixed.robust.compare
    old = both[:, :4].any(1)
    new = both[:, 4:10].any(1) & ~old
    exclusive = new & ~dura.any(1) & ~gain.any(1) & ~control.any(1)
    result = dict(rows=len(hit), native=int(official.sum()), pawr=int(fixed.sum()), ref=int(ref.sum()),
                  support=int(eligible.sum()), windows=int(support.sum()), coverage={})
    for i, rate in enumerate(RATES):
        page = result["coverage"][str(rate)] = {}
        for mode, write in (("fixed", eligible & (admission > threshold[i])),
                            ("matched", q.stage.ranked_write(eligible, admission, rate))):
            detail = page[mode] = dict(writes=int(write.sum()),
                                       previous=int((write & ~ref & old).sum()),
                                       novel=int((write & ~ref & new).sum()),
                                       exclusive=int((write & ~ref & exclusive).sum()),
                                       vs_split=int((write & ~both[:, 0] & both.any(1)).sum()),
                                       options={}, replacements={})
            for j, name in enumerate(OPTIONS):
                restored = torch.where(write, both[:, j], fallback)
                detail["options"][name] = dict(vs_native=compare(restored, official, everyone),
                    vs_pawr=compare(restored, fixed, everyone), vs_split=compare(both[:, j], both[:, 0], write),
                    vs_dura=compare(both[:, j], dura[:, j], write), vs_gain=compare(both[:, j], gain[:, j], write))
            for j, name in enumerate(REPLACEMENTS):
                upgraded = both[:, OPTIONS.index(name)]
                prior = both[:, 2 + j % 2]
                detail["replacements"][name] = dict(both=compare(upgraded, prior, write),
                    dura=compare(upgraded, control[:, 2*j], write), gain=compare(upgraded, control[:, 2*j+1], write))
    return result


@torch.no_grad()
def evaluate(project, side, modules, state, paired, reader, bank, rows, batch, threshold, clean_cut):
    clean = bank["clean"][rows.tolist()]
    pseudo = torch.cat([reader(x.cuda()).argmax(1) for x in clean.split(batch)])
    pa, amp, dose, limit = q.compact.teacher(project, side)
    result = []
    for view, packets in enumerate(q.prior.prev.source_views(project, side, bank, rows)):
        parts = []
        geom = []
        for i in range(0, len(rows), batch):
            y = packets[i:i+batch].cuda()
            refs, wave, controls, support, a, clean_level = observe(y, modules, state, paired)
            baseline = refs[:, 2 if side == "wisig" else 3]
            fixed = q.compact.forward(pa, amp, dose, limit, y)
            iq = torch.cat((torch.stack((y, refs[:, 1], baseline, fixed), 1), wave.flatten(1, 2), controls), 1)
            prediction = q.study.classified(reader, iq, batch, q.dual.identity.CLASSES_PER_SIDE[side]).argmax(2)
            hit = prediction.cpu() == pseudo[i:i+len(y)].cpu()[:, None]
            parts.append((hit, support.cpu(), a.cpu(), clean_level.cpu()))
            if view > 0:
                geom.append(geometry(y, refs[:, 1], wave, clean[i:i+len(y)].cuda(), support, a > threshold[-1].item()))
        record = summarize(*(torch.cat(v) for v in zip(*parts, strict=True)), threshold, clean_cut)
        if geom:
            count = sum(item[0] for item in geom)
            sums = torch.stack([item[1] for item in geom]).sum(0)
            positives = torch.stack([item[2] for item in geom]).sum(0)
            record["geometry"] = dict(windows=count, axes=("waveform", "lag", "spectrum"),
                                      sums=sums.tolist(), positive=positives.tolist())
        result.append(record)
        print("PAWR_PAIRED_GEOMETRY_U_VIEW", side, view, len(rows), flush=True)
    return result


def run(project, side, out, batch):
    start = time.perf_counter()
    paths, seed_model = q.prior.source_parent(project, side)
    reader = q.dual.identity.reader(project, side)
    q.study.smoke(paths, seed_model, reader, side)
    state = (paths, seed_model, q.ratio.adoption.load_rank(project, side), q.ratio.residual.fixed.robust.frozen_raw(project, side),
             q.ratio.load_paths(project, side), q.m.frozen_gates(project, side), q.cg.cross.previous.cutoff(project, side))
    reference, paired, threshold, clean_cut = route.parent_models(project, side)
    previous = turn.previous_components(project, side, threshold, clean_cut)
    torch.manual_seed(SEED)
    local, contextual = (adapters(wide).cuda() for wide in (False, True))
    modules = (reference, previous, local, contextual)
    with torch.no_grad():
        probe = torch.randn(2, 256 if side == "wisig" else 8192, device="cuda", dtype=torch.complex64)
        traces = native.trace_variants(paths, probe, (local, contextual))
        for ends, middles in traces:
            torch.testing.assert_close(ends[:, 1:], ends[:, :1].expand_as(ends[:, 1:]), rtol=3e-5, atol=3e-6)
            torch.testing.assert_close(middles[:, 1:], middles[:, :1].expand_as(middles[:, 1:]), rtol=3e-5, atol=3e-6)
        refs, waves, controls, support, *_ = observe(probe, modules, state, paired)
        if waves.shape != (2, len(OPTIONS), 3, probe.shape[-1]) or controls.shape != (2, 8, probe.shape[-1]):
            raise ValueError("Unexpected equal-dose paired geometry support")
    print("PAWR_PAIRED_GEOMETRY_REAL_CHECKPOINT_NO_QUERY_PASS", side, flush=True)
    bank, branch, held, panels = source_roles(project, side)
    data = native.fit_cache(project, side, paths, bank, branch, batch)
    losses = {}
    for name, model in (("local", local), ("contextual", contextual)):
        losses[name] = native.train(paths, model, data, side, objective=paired_loss, steps=STEPS, seed=SEED)
        model.eval().requires_grad_(False)
    del data
    q.compact.save(out/"paired-geometry.pt", dict(side=side, dose=DOSE, options=OPTIONS,
                    local=local.state_dict(), contextual=contextual.state_dict(), threshold=threshold, clean_cut=clean_cut))
    result = [evaluate(project, side, modules, state, paired, reader, held, ids, batch, threshold, clean_cut)
              for ids in panels]
    q.dual.bench.write_json(out/"source-u.json", dict(side=side, dose=DOSE, fit=len(branch),
        hold=[len(ids) for ids in panels], branch_losses=losses, options=OPTIONS, panels=result,
        elapsed_seconds=time.perf_counter()-start,
        claim="Own-side source U pairs and frozen clean pseudo-class evaluation. LoRa historical replay."))
    print("PAWR_PAIRED_GEOMETRY_U_COMPLETE", side, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=("scan",))
    p.add_argument("side", choices=("wisig", "lora"))
    p.add_argument("project", type=Path)
    p.add_argument("run", type=Path)
    a = p.parse_args()
    out = a.run / a.side
    if (out/"paired-geometry.pt").exists() or (out/"source-u.json").exists():
        raise FileExistsError("Paired geometry artifact already exists")
    run(a.project, a.side, out, 24 if a.side == "wisig" else 8)
