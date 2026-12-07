"""Test supervised noise and signal power only in the front-end denoiser."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .r168_branch_prefix_run import dispatch, pick
from .r168_shared_factorial import source_checkpoint
from .r168_shared_source_run import (
    BATCH, POOL_PER_RX, SIDES, VIEWS, bind_simulator, classify, evaluation_case,
    iq, panel, read, relative, replay, scoring_reader, source_u, training_case, write,
)
from .r168_shared_trainable import energy, solve
from .r168_single_denoise import (
    BANDS, CG_STEPS, SPECTRAL_RUN, calibrate, edit_rms, gated, inverse_groups,
    spectral_bands, spectral_features, u_partitions,
)
from .simulator_inversion import expected_noise_power
from .simulator_joint_restorer import SimulatorAction


SEED = 2026120777
HEAD_STEPS = 240
JOINT_STEPS = 360
EPS = 1e-8
COMPLEX_RUN = SPECTRAL_RUN.removesuffix("r01") + "r02"
MODES = (
    "full_r168", "no_edit", "true_powers", "learned_noise", "learned_both",
    "true_powers_ungated", "learned_both_ungated", "reference_gain",
)
METRICS = ("observation_nmse", "r168_output_nmse", "edit_rms")
PAIRS = (
    ("true_powers", "no_edit"),
    ("learned_noise", "true_powers"),
    ("learned_both", "learned_noise"),
    ("learned_both", "no_edit"),
    ("learned_both", "spectral"),
    ("learned_both", "complex"),
    ("true_powers_ungated", "no_edit"),
    ("reference_gain", "no_edit"),
)


def band_targets(y, z, expected_power):
    scale = energy(y).clamp_min(EPS)
    return expected_power / scale, spectral_bands(z).abs().square().mean(-1) / scale


def from_gain(bands, gain):
    bins = (bands * gain[..., None]).flatten(-2)
    return torch.fft.ifft(torch.fft.ifftshift(bins, dim=-1), norm="ortho")


def wiener_edit(bands, noise, signal):
    return from_gain(bands, (noise / (noise + signal).clamp_min(EPS)).clamp(0., .95))


def oracle_edit(bands, reference):
    """Minimize bandwise waveform error with real attenuation and the same cap."""
    numerator = (bands.conj() * (bands - reference)).real.sum(-1)
    denominator = bands.abs().square().sum(-1).clamp_min(EPS)
    return from_gain(bands, (numerator / denominator).clamp(0., .95))


class WienerDenoiser(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(BANDS + 6, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU())
        self.noise_head = nn.Sequential(nn.Linear(64, 16), nn.SiLU(), nn.Linear(16, 1))
        self.signal_head = nn.Linear(64, BANDS)
        nn.init.zeros_(self.noise_head[-1].weight)
        nn.init.constant_(self.noise_head[-1].bias, -4.)
        nn.init.zeros_(self.signal_head.weight)
        nn.init.constant_(self.signal_head.bias, -.15)

    def estimate(self, y):
        bands = spectral_bands(y)
        features = spectral_features(y, bands)
        hidden = self.encoder(features)
        noise = self.noise_head(hidden).clamp(-18.5, 4.).exp()
        signal = (features[:, :BANDS] + self.signal_head(hidden)).clamp(-18.5, 4.).exp()
        return bands, noise, signal

    def forward(self, y):
        return wiener_edit(*self.estimate(y))


def power_supervision(noise, signal, target_noise, target_signal):
    def log_error(estimated, target):
        return F.smooth_l1_loss(estimated.clamp_min(EPS).log(), target.clamp_min(EPS).log())
    return log_error(noise, target_noise) + log_error(signal, target_signal)


def source_power(rt, side, pool):
    packets, ids, rx = source_u(rt, side, POOL_PER_RX)

    def row(i):
        waves, _, power = training_case(side, packets[i], ids[i], rx[i], i, with_power=True)
        return waves, power

    with ThreadPoolExecutor(max_workers=5) as executor:
        records = list(executor.map(row, range(len(packets))))
    replayed = (iq(np.stack([wave[j] for wave, _ in records])) for j in range(3))
    if not all(torch.allclose(a, b, rtol=3e-5, atol=3e-6) for a, b in zip(replayed, pool, strict=True)):
        raise ValueError("Noise power labels must match the fixed legal U observations")
    print("SOURCE_POWER_LABELS", side, len(records), flush=True)
    return pool[0].real.new_tensor([p for _, p in records])[:, None]


@torch.no_grad()
def smoke(rt, side):
    packets, _, _ = source_u(rt, side, 1)
    y = iq(packets[:BATCH])
    model = WienerDenoiser().cuda().eval()
    unchanged, active = gated(y, model(y), None)
    if not torch.equal(unchanged, y) or active.any():
        raise ValueError("Disabled Wiener front must preserve native IQ")
    classify(scoring_reader(rt, side), unchanged.repeat(len(MODES), 1), side)
    print("REAL_CHECKPOINT_NO_QUERY_SMOKE_PASS", side, y.shape[-1], flush=True)


def fit(rt, side):
    smoke(rt, side)
    pool, fit_ids, held_ids = u_partitions(source_checkpoint(rt), side)
    powers = source_power(rt, side, pool)
    root = Path(rt["run_root"]) / side
    rng = np.random.default_rng(SEED)
    torch.manual_seed(SEED)
    model = WienerDenoiser().cuda()

    def update(loss, opt, phase, step, total):
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite {phase} loss")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step in (0, total - 1) or (step + 1) % 60 == 0:
            print(phase, side, step + 1, float(loss.detach()), flush=True)

    def objective(x, y, z, exact_power, heads_only=False):
        bands, noise, signal = model.estimate(y)
        head = power_supervision(noise, signal, *band_targets(y, z, exact_power))
        if heads_only:
            return head, y
        estimate = y - wiener_edit(bands, noise, signal)
        observation = relative(estimate, z, energy(y).clamp_min(.01))
        clean = (energy(model(x)) / energy(x).clamp_min(.01)).mean()
        return observation + .20 * clean + .10 * head, estimate

    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=1e-4)
    for phase, steps in (("POWER_HEADS", HEAD_STEPS), ("OBSERVATION", JOINT_STEPS)):
        for step in range(steps):
            indices = rng.choice(fit_ids, 12, replace=False)
            x, pair, z, exact = pick((*pool, powers), indices)
            loss, _ = objective(x, pair[:, step % 2], z, exact, phase == "POWER_HEADS")
            update(loss, optimizer, phase, step, steps)
    groups, selected = inverse_groups(rt, side, pool, fit_ids, rng, with_indices=True)
    (selected_power,) = pick((powers,), selected)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0004, weight_decay=1e-4)
    for step in range(CG_STEPS):
        group = step % len(groups)
        x, pair, z, teacher, action, zero = groups[group]
        y = pair[:, (step // len(groups)) % 2]
        loss, corrected = objective(x, y, z, selected_power[group*BATCH:(group+1)*BATCH])
        loss = loss + .50 * relative(solve(corrected, action, zero), teacher, energy(teacher).clamp_min(.02))
        update(loss, optimizer, "FIXED_CG12", step, CG_STEPS)
    model.eval()
    threshold, calibration = calibrate(model, pick(pool, held_ids))
    with (root / "model.pt").open("xb") as stream:
        torch.save(model.state_dict(), stream)
    write(root / "fit.json", dict(status="WEIGHTS_FROZEN", commit=rt["code_commit"], threshold=threshold,
          calibration=calibration, fit_u=len(fit_ids), calibration_u=len(held_ids), inverse_u=len(selected),
          head_steps=HEAD_STEPS, observation_steps=JOINT_STEPS, inverse_steps=CG_STEPS,
          parameters=sum(p.numel() for p in model.parameters()),
          source_v_reads=0, source_truth_reads=0, target_reads=0))
    print("WEIGHTS_FROZEN", side, threshold, flush=True)


def power_absolute_error(predicted, reference):
    return (10 * (predicted.clamp_min(EPS).log10() - reference.clamp_min(EPS).log10())).abs()


@torch.no_grad()
def predict(rt, side):
    root, project = Path(rt["run_root"]) / side, Path(rt["project"])
    fit_state = read(root / "fit.json")
    if (fit_state["status"], fit_state["commit"]) != ("WEIGHTS_FROZEN", rt["code_commit"]):
        raise ValueError("Unexpected denoiser checkpoint")
    model = WienerDenoiser().cuda().eval()
    model.load_state_dict(torch.load(root / "model.pt", weights_only=True))
    reader = scoring_reader(rt, side)
    ids, rx, day = panel(project, side)
    original, render = replay.replay_inputs(project, side, ids, rx, day, with_action=True)
    decisions, metrics, powers = [], [], []
    for view in VIEWS:
        labels, detail, power_error = [], [], []
        for start in range(0, len(ids), BATCH):
            values, exact = [], []
            for i in range(start, min(start + BATCH, len(ids))):
                traced = None if view == "clean" else render(i, view)
                values.append(evaluation_case(original[i], view, lambda: traced, side))
                exact.append(0. if traced is None else expected_noise_power(traced[5], traced[6], traced[3]))
            _, y, z = (iq(np.stack([row[j] for row in values])) for j in range(3))
            bands, noise, signal = model.estimate(y)
            n_star, z_star = band_targets(y, z, y.real.new_tensor(exact)[:, None])
            true_edit = wiener_edit(bands, n_star, z_star)
            noise_edit = wiener_edit(bands, noise, z_star)
            both_edit = wiener_edit(bands, noise, signal)
            reference_edit = oracle_edit(bands, spectral_bands(z))
            _, active = gated(y, both_edit, fit_state["threshold"])
            observations = (z, y, y-active*true_edit, y-active*noise_edit, y-active*both_edit,
                            y-true_edit, y-both_edit, y-reference_edit)
            action = SimulatorAction.pack([row[3] for row in values], y.device)
            zero = y.real.new_zeros((len(y), 1))
            outputs = tuple(solve(observed, action, zero) for observed in observations)
            labels.append(classify(reader, torch.cat(outputs), side).reshape(len(MODES), len(y)))
            detail.append(torch.stack([
                torch.cat((energy(observed-z) / energy(z).clamp_min(1e-7),
                           energy(result-outputs[0]) / energy(outputs[0]).clamp_min(1e-7),
                           edit_rms(y, observed-y)), -1)
                for observed, result in zip(observations, outputs, strict=True)
            ]).cpu().numpy())
            power_error.append(torch.cat((power_absolute_error(noise, n_star),
                                          power_absolute_error(signal, z_star).median(-1).values[:, None]), -1).cpu().numpy())
        decisions.append(np.concatenate(labels, axis=1))
        metrics.append(np.concatenate(detail, axis=1))
        powers.append(np.concatenate(power_error))
        print("SOURCE_VIEW_FROZEN", side, view, len(ids), flush=True)
    with (root / "predictions.npz").open("xb") as stream:
        np.savez(stream, ids=ids, rx=rx, day=day, decisions=decisions, metrics=metrics, powers=powers)


def score(rt):
    from .unified_inherited_v_truth import source_truth

    root, project = Path(rt["run_root"]), Path(rt["project"])
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or read(root / "state.json")["status"] != "PREDICTIONS_FROZEN":
        raise ValueError("Require both frozen prediction files and a separate CPU scorer")
    comparison_roots = {name: project / "runs" / run for name, run in
                        (("spectral", SPECTRAL_RUN), ("complex", COMPLEX_RUN))}
    for previous in comparison_roots.values():
        if read(previous / "state.json") != dict(status="SOURCE_SCORED", truth_last=True, target_reads=0):
            raise ValueError("Require completed source-only comparisons")
    frozen = {}
    for side in SIDES:
        with np.load(root / side / "predictions.npz", allow_pickle=False) as data:
            ids, rx, day, labels, stats, powers = (data[k] for k in
                ("ids", "rx", "day", "decisions", "metrics", "powers"))
        shape = (len(VIEWS), len(MODES), len(ids))
        keys = ids, rx, day
        if (labels.shape != shape or stats.shape != (*shape, len(METRICS))
                or powers.shape != (len(VIEWS), len(ids), 2)
                or not np.isfinite(stats).all() or not np.isfinite(powers).all()
                or not all(np.array_equal(a, b) for a, b in zip(keys, panel(project, side), strict=True))):
            raise ValueError("Incomplete or mismatched source predictions")
        previous_labels = {}
        for name, previous in comparison_roots.items():
            with np.load(previous / side / "predictions.npz", allow_pickle=False) as data:
                old = data["decisions"]
                if (old.shape != (len(VIEWS), 4, len(ids)) or not np.array_equal(old[:, :2], labels[:, :2])
                        or not all(np.array_equal(a, b) for a, b in zip(keys, (data[k] for k in ("ids", "rx", "day")), strict=True))):
                    raise ValueError(f"Unmatched physical keys or baseline identity in {name}")
                previous_labels[name] = old[:, 2]
        frozen[side] = ids, rx, labels, stats, powers, previous_labels
    results = {}
    rng = np.random.default_rng(SEED)
    for side, (ids, rx, labels, stats, powers, previous_labels) in frozen.items():
        truth = source_truth(project, side, ids, rx)
        hits = {name: labels[:, j] == truth for j, name in enumerate(MODES)}
        hits.update({name: value == truth for name, value in previous_labels.items()})
        strata = [np.flatnonzero(rx == key) for key in np.unique(rx)]
        draws = np.concatenate([rng.choice(row, (2000, len(row))) for row in strata], axis=1)

        def summarize(rows):
            def paired(left, right):
                delta = hits[left][rows].astype(np.int8) - hits[right][rows]
                ci = np.quantile(100*delta.mean(0)[draws].mean(-1), [.025, .975])
                return dict(net=int(delta.sum()), fixed=int((delta > 0).sum()),
                            harmed=int((delta < 0).sum()), ci95_pp=ci.tolist())
            modes = {}
            for j, name in enumerate(MODES):
                values = stats[rows, j]
                modes[name] = dict(correct=int(hits[name][rows].sum()),
                                   edited=int((values[..., -1] > 0).sum()),
                                   changed_predictions=int((labels[rows, j] != labels[rows, 0]).sum()),
                                   median=dict(zip(METRICS, np.median(values, axis=(0, 1)).tolist())),
                                   vs_r168=paired(name, "full_r168"))
            previous = {name: int(hits[name][rows].sum()) for name in previous_labels}
            pairs = {left + "__vs__" + right: paired(left, right) for left, right in PAIRS}
            noise, signal = np.median(powers[rows], axis=(0, 1)).tolist()
            return dict(n=hits["full_r168"][rows].size, modes=modes, previous=previous,
                        pairs=pairs, noise_power_abs_db=noise, signal_power_abs_db=signal)

        results[side] = dict(cases={view: summarize([i]) for i, view in enumerate(VIEWS)},
                             practical=summarize(slice(1, None)))
    write(root / "scores.json", dict(status="SOURCE_SCORED", truth_last=True, target_reads=0, results=results))
    print("WIENER_DENOISE_TRUTH_LAST_COMPLETE", len(SIDES), len(VIEWS), len(MODES), flush=True)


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
