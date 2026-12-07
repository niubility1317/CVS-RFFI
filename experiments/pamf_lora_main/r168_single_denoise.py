"""Only replace exact subtraction in the complete R168 source reference."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .r168_branch_prefix_run import dispatch, pick
from .r168_observation_denoiser import cap_edit
from .r168_shared_factorial import source_checkpoint
from .r168_shared_source_run import (
    BATCH, POOL_PER_RX, SIDES, VIEWS, bind_simulator, classify, evaluation_case,
    iq, panel, read, relative, replay, scoring_reader, source_u, training_case, write,
)
from .r168_shared_trainable import energy, solve
from .simulator_joint_restorer import SimulatorAction


SEED = 2026120777
BANDS = 32
OBS_STEPS = 600
CG_STEPS = 84
MODES = ("full_r168", "no_edit", "learned_gated", "learned_ungated")
METRICS = ("observation_nmse", "r168_output_nmse", "original_iq_nmse", "edit_rms")
SPECTRAL_RUN = "20261207-diagnostic-r168-single-subtraction-lora-wisig-s2026120777-r01"


def spectral_bands(y):
    spectrum = torch.fft.fftshift(torch.fft.fft(y, norm="ortho"), dim=-1)
    return spectrum.unflatten(-1, (BANDS, -1))


def spectral_features(y, bands):
    power = energy(y).clamp_min(1e-8)
    profile = (bands.abs().square().mean(-1) / power).clamp_min(1e-8).log()
    corr = [(y[:, lag:] * y[:, :-lag].conj()).mean(-1, keepdim=True).abs() / power
            for lag in (1, 2, 4, 8, 16, 64)]
    return torch.cat((profile, *corr), -1)


class SpectralSubtractor(nn.Module):
    """Bounded magnitude shrinkage in signed bands of the original FFT."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(BANDS + 6, 64), nn.SiLU(),
                                 nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, BANDS))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.constant_(self.net[-1].bias, -3.5)

    def spectral_terms(self, y):
        bands = spectral_bands(y)
        gain = .95 * self.net(spectral_features(y, bands)).sigmoid()
        return bands, gain[..., None]

    def forward(self, y):
        bands, gain = self.spectral_terms(y)
        edit_bins = (bands * gain).flatten(-2)
        return torch.fft.ifft(torch.fft.ifftshift(edit_bins, dim=-1), norm="ortho")


def local_innovation(y, lag):
    inner = y[:, lag:-lag] - .5 * (y[:, :-2*lag] + y[:, 2*lag:])
    edge = torch.zeros_like(y[:, :lag])
    return torch.cat((edge, inner, edge), -1)


class ComplexSubtractor(SpectralSubtractor):
    """Add an IQ-equivariant local edit inside the spectrum kept by the base path."""

    def __init__(self):
        super().__init__()
        self.local = nn.Sequential(nn.Conv1d(6, 16, 9, padding=4), nn.SiLU(),
                                   nn.Conv1d(16, 16, 5, padding=4, dilation=2), nn.SiLU(),
                                   nn.Conv1d(16, 4, 1))
        nn.init.zeros_(self.local[-1].weight)
        nn.init.zeros_(self.local[-1].bias)

    def forward(self, y):
        bands, gain = self.spectral_terms(y)
        base = torch.fft.ifft(torch.fft.ifftshift((bands * gain).flatten(-2), dim=-1), norm="ortho")
        kept = y - base
        scale = energy(y).clamp_min(1e-12).sqrt()
        short, medium = (local_innovation(kept / scale, lag) for lag in (1, 4))
        agreement = (short.conj() * medium).real / (short.abs() * medium.abs()).clamp_min(.01)
        features = torch.stack((y.abs() / scale, kept.abs() / scale, base.abs() / scale,
                                short.abs(), medium.abs(), agreement), 1)
        real, imag = (.20 * self.local(features).tanh()).chunk(2, dim=1)
        coefficients = torch.complex(real, imag)
        local = (coefficients[:, 0] * short + coefficients[:, 1] * medium) * scale
        local_fft = torch.fft.fftshift(torch.fft.fft(local, norm="ortho"), dim=-1)
        inside = local_fft.unflatten(-1, (BANDS, -1)) * (1. - gain).square()
        correction = torch.fft.ifft(torch.fft.ifftshift(inside.flatten(-2), dim=-1), norm="ortho")
        return base + cap_edit(correction, y, .16)


def denoiser(rt):
    return {"spectral": SpectralSubtractor, "complex": ComplexSubtractor}[rt.get("denoiser", "spectral")]()


def edit_rms(y, edit):
    return (energy(edit) / energy(y).clamp_min(1e-12)).sqrt()


def gated(y, edit, threshold):
    if threshold is None:
        active = torch.zeros_like(y.real[:, :1], dtype=torch.bool)
    else:
        active = edit_rms(y, edit) > threshold
    return y - edit * active, active


def u_partitions(parent, side):
    with np.load(parent / f"{side}-source-u.npz", allow_pickle=False) as data:
        x, pair, z = tuple(iq(data[f"arr_{i}"]) for i in range(3))
    n = 8192 if side == "lora" else 256
    count = 5 * POOL_PER_RX
    if (x.shape, pair.shape, z.shape) != ((count, n), (count, 2, n), (count, n)):
        raise ValueError("Unexpected R168 source U cache")
    rows = np.arange(count).reshape(5, POOL_PER_RX)
    return (x, pair, z), rows[:, :48].flatten(), rows[:, 48:].flatten()


def inverse_groups(rt, side, pool, fit_ids, rng, *, with_indices=False):
    """Reconstruct exact actions for a fixed, equally scene-stratified source U subset."""
    chosen = np.concatenate([rng.choice(fit_ids[fit_ids % len(VIEWS) == i], 8, replace=False)
                             for i in range(len(VIEWS))])
    rng.shuffle(chosen)
    packets, ids, rx = source_u(rt, side, POOL_PER_RX)

    def draw(i):
        return training_case(side, packets[i], ids[i], rx[i], int(i), with_action=True)

    with ThreadPoolExecutor(max_workers=4) as jobs:
        traced = list(jobs.map(draw, chosen))
    known = tuple(iq(np.stack([waves[j] for waves, _ in traced])) for j in range(3))
    old = pick(pool, chosen)
    if not all(torch.allclose(a, b, rtol=3e-5, atol=3e-6) for a, b in zip(known, old, strict=True)):
        raise ValueError("Exact training actions do not match the recorded legal source IQ")
    groups = []
    for start in range(0, len(traced), BATCH):
        rows = slice(start, start + BATCH)
        x, y, z = (wave[rows] for wave in known)
        action = SimulatorAction.pack([a for _, a in traced[rows]], x.device)
        zero = x.real.new_zeros((len(x), 1))
        with torch.no_grad():
            teacher = solve(z, action, zero)
        groups.append((x, y, z, teacher, action, zero))
    return (groups, chosen) if with_indices else groups


def supervised(model, x, y, z):
    removed = model(y)
    obj = relative(y - removed, z, energy(y).clamp_min(.01))
    return obj + .20 * (energy(model(x)) / energy(x).clamp_min(.01)).mean()


@torch.no_grad()
def calibrate(model, held):
    x, pair, z = held
    y = pair[:, 1]
    # Use zero-amplitude edits on all calibration Clean inputs, then select by held U waveforms.
    edit = model(y)
    scores = edit_rms(y, edit)
    clean_limit = float(edit_rms(x, model(x)).max())
    thresholds = {clean_limit, *(float(v) for v in torch.quantile(scores.flatten(),
                  y.real.new_tensor((.40, .55, .70, .85, .95))) if float(v) >= clean_limit)}
    best, checks = (0., None), []
    scale = energy(y).clamp_min(.01)
    for threshold in sorted(thresholds):
        corrected, active = gated(y, edit, threshold)
        delta = (energy(y - z) - energy(corrected - z)) / scale
        utility = float((delta.clamp_min(0.) + 2 * delta.clamp_max(0.)).sum())
        checks.append(dict(threshold=threshold, utility=utility, active=int(active.sum())))
        if utility > best[0]:
            best = utility, threshold
    return best[1], dict(clean_limit=clean_limit, candidates=checks, selected_utility=best[0])


@torch.no_grad()
def smoke(rt, side):
    packets, _, _ = source_u(rt, side, 1)
    y = iq(packets[:BATCH])
    model = denoiser(rt).cuda().eval()
    unchanged, active = gated(y, model(y), None)
    if not torch.equal(unchanged, y) or active.any():
        raise ValueError("Disabled denoiser must preserve native IQ")
    classify(scoring_reader(rt, side), unchanged.repeat(len(MODES), 1), side)
    print("REAL_CHECKPOINT_NO_QUERY_SMOKE_PASS", side, y.shape[-1], flush=True)


def fit(rt, side):
    smoke(rt, side)
    pool, fit_ids, held_ids = u_partitions(source_checkpoint(rt), side)
    root = Path(rt["run_root"]) / side
    rng = np.random.default_rng(SEED)
    torch.manual_seed(SEED)
    model = denoiser(rt).cuda()

    def update(loss, optimizer, phase, step):
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite {phase} loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step == 0 or (step + 1) % (100 if phase == "OBSERVATION" else 14) == 0:
            print(phase, side, step + 1, float(loss.detach()), flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=1e-4)
    for step in range(OBS_STEPS):
        rows = rng.choice(fit_ids, 12, replace=False)
        x, pair, z = pick(pool, rows)
        update(supervised(model, x, pair[:, step % 2], z), opt, "OBSERVATION", step)
    groups = inverse_groups(rt, side, pool, fit_ids, rng)
    opt = torch.optim.AdamW(model.parameters(), lr=.0004, weight_decay=1e-4)
    for step in range(CG_STEPS):
        x, pair, z, reference, action, zero = groups[step % len(groups)]
        y = pair[:, (step // len(groups)) % 2]
        edit = model(y)
        objective = relative(y - edit, z, energy(y).clamp_min(.01))
        objective = objective + .20 * (energy(model(x)) / energy(x).clamp_min(.01)).mean()
        objective = objective + .5 * relative(solve(y - edit, action, zero), reference,
                                              energy(reference).clamp_min(.02))
        update(objective, opt, "FIXED_CG12", step)
    model.eval()
    threshold, calibration = calibrate(model, pick(pool, held_ids))
    with (root / "model.pt").open("xb") as out:
        torch.save(model.state_dict(), out)
    write(root / "fit.json", dict(status="WEIGHTS_FROZEN", commit=rt["code_commit"], threshold=threshold,
          calibration=calibration, fit_u=len(fit_ids), calibration_u=len(held_ids), inverse_u=len(groups)*BATCH,
          observation_steps=OBS_STEPS, inverse_steps=CG_STEPS,
          parameters=sum(p.numel() for p in model.parameters()), denoiser=rt.get("denoiser", "spectral"),
          source_v_reads=0, source_truth_reads=0, target_reads=0))
    print("WEIGHTS_FROZEN", side, threshold, flush=True)


@torch.no_grad()
def predict(rt, side):
    root, project = Path(rt["run_root"]) / side, Path(rt["project"])
    info = read(root / "fit.json")
    if info["status"] != "WEIGHTS_FROZEN" or info["commit"] != rt["code_commit"]:
        raise ValueError("Unexpected denoiser checkpoint")
    if info.get("denoiser", "spectral") != rt.get("denoiser", "spectral"):
        raise ValueError("Frozen denoiser architecture differs from the runtime")
    model = denoiser(rt).cuda().eval()
    model.load_state_dict(torch.load(root / "model.pt", weights_only=True))
    reader = scoring_reader(rt, side)
    ids, rx, day = panel(project, side)
    original, render = replay.replay_inputs(project, side, ids, rx, day, with_action=True)
    decisions, metrics = [], []
    for view in VIEWS:
        labels, stats = [], []
        for start in range(0, len(ids), BATCH):
            rows = range(start, min(start + BATCH, len(ids)))
            values = [evaluation_case(original[i], view, lambda i=i: render(i, view), side) for i in rows]
            x, y, z = (iq(np.stack([row[i] for row in values])) for i in range(3))
            action = SimulatorAction.pack([row[3] for row in values], y.device)
            zero = y.real.new_zeros((len(y), 1))
            edit = model(y)
            protected, _ = gated(y, edit, info["threshold"])
            observations = z, y, protected, y - edit
            solutions = tuple(solve(observed, action, zero) for observed in observations)
            labels.append(classify(reader, torch.cat(solutions), side).reshape(len(MODES), len(y)))
            stats.append(torch.stack([
                torch.cat((energy(observed-z) / energy(z).clamp_min(1e-7),
                           energy(solution-solutions[0]) / energy(solutions[0]).clamp_min(1e-7),
                           energy(solution-x) / energy(x).clamp_min(1e-7),
                           edit_rms(y, observed-y)), -1)
                for observed, solution in zip(observations, solutions, strict=True)
            ]).cpu().numpy())
        decisions.append(np.concatenate(labels, axis=1))
        metrics.append(np.concatenate(stats, axis=1))
        print("SOURCE_VIEW_FROZEN", side, view, len(ids), flush=True)
    with (root / "predictions.npz").open("xb") as out:
        np.savez(out, ids=ids, rx=rx, day=day, decisions=decisions, metrics=metrics)


def score(rt):
    from .unified_inherited_v_truth import source_truth

    root, project = Path(rt["run_root"]), Path(rt["project"])
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or read(root / "state.json")["status"] != "PREDICTIONS_FROZEN":
        raise ValueError("Require both prediction artifacts and an independent CPU scorer")
    previous_root = None
    if rt.get("denoiser") == "complex":
        previous_root = project / "runs" / SPECTRAL_RUN
        if read(previous_root / "state.json") != dict(status="SOURCE_SCORED", truth_last=True, target_reads=0):
            raise ValueError("Expected a completed, source-only spectral comparison")
    frozen = {}
    for side in SIDES:
        with np.load(root / side / "predictions.npz", allow_pickle=False) as data:
            ids, rx, day, y, metrics = (data[k] for k in ("ids", "rx", "day", "decisions", "metrics"))
        expected = (len(VIEWS), len(MODES), len(ids))
        if (y.shape != expected or metrics.shape != (*expected, len(METRICS)) or not np.isfinite(metrics).all()
                or not all(np.array_equal(a, b) for a, b in zip((ids, rx, day), panel(project, side), strict=True))):
            raise ValueError(f"Incomplete or mismatched predictions for {side}")
        previous = None
        if previous_root is not None:
            with np.load(previous_root / side / "predictions.npz", allow_pickle=False) as old:
                prior = old["decisions"]
                if (prior.shape != expected or not np.array_equal(prior[:, :2], y[:, :2])
                        or not all(np.array_equal(a, old[key]) for a, key in
                                   zip((ids, rx, day), ("ids", "rx", "day"), strict=True))):
                    raise ValueError("Spectral predecessor predictions do not match the same-panel anchors")
                previous = prior[:, MODES.index("learned_gated")]
        frozen[side] = ids, rx, y, metrics, previous

    rng = np.random.default_rng(SEED)
    result = {}
    for side, (ids, rx, y, metrics, previous) in frozen.items():
        truth = source_truth(project, side, ids, rx)
        hits = y == truth
        previous_hits = None if previous is None else previous == truth
        strata = [np.flatnonzero(rx == key) for key in np.unique(rx)]
        draws = np.concatenate([rng.choice(row, (2000, len(row))) for row in strata], axis=1)

        def summarize(rows):
            h, d = hits[rows], metrics[rows]
            modes = {}
            for j, mode in enumerate(MODES):
                delta = h[:, j].astype(np.int8) - h[:, 0]
                ci = np.quantile(100 * delta.mean(0)[draws].mean(-1), [.025, .975])
                vals = d[:, j]
                modes[mode] = dict(correct=int(h[:, j].sum()), net_vs_r168=int(delta.sum()),
                                   fixed=int((delta > 0).sum()), harmed=int((delta < 0).sum()),
                                   ci95_pp_vs_r168=ci.tolist(), edited=int((vals[..., -1] > 0).sum()),
                                   changed_predictions=int((y[rows, j] != y[rows, 0]).sum()),
                                   edit_p90=float(np.quantile(vals[..., -1], .9)),
                                   median=dict(zip(METRICS, np.median(vals, axis=(0, 1)).tolist())))
            result = dict(n=int(h.shape[0] * h.shape[-1]), modes=modes)
            if previous_hits is not None:
                old = previous_hits[rows]
                delta = h[:, MODES.index("learned_gated")].astype(np.int8) - old
                ci = np.quantile(100 * delta.mean(0)[draws].mean(-1), [.025, .975])
                result["matched_spectral"] = dict(correct=int(old.sum()), net_delta=int(delta.sum()),
                                                 fixed=int((delta > 0).sum()), harmed=int((delta < 0).sum()),
                                                 ci95_pp=ci.tolist())
            return result

        result[side] = dict(cases={view: summarize([i]) for i, view in enumerate(VIEWS)},
                            practical=summarize(slice(1, None)))
    write(root / "scores.json", dict(status="SOURCE_SCORED", truth_last=True, target_reads=0, results=result))
    print("SINGLE_DENOISE_TRUTH_LAST_COMPLETE", len(SIDES), len(VIEWS), len(MODES), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("dispatch", "fit", "predict", "score"))
    parser.add_argument("runtime", type=Path)
    parser.add_argument("side", nargs="?", choices=SIDES)
    args = parser.parse_args()
    rt = read(args.runtime)
    if args.stage == "dispatch":
        dispatch(args.runtime, rt)
    elif args.stage == "score":
        score(rt)
    else:
        bind_simulator(rt)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        {"fit": fit, "predict": predict}[args.stage](rt, args.side)


if __name__ == "__main__":
    main()
