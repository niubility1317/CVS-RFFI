"""Measure power sensitivity and the value of a repeat direction with exact R168 action."""

import argparse
import os
from pathlib import Path

import numpy as np
import torch

from .r168_branch_prefix_run import dispatch
from .r168_observation_denoiser import ideal_dose
from .r168_shared_source_run import (
    BATCH, SIDES, VIEWS, bind_simulator, classify, evaluation_case, iq, panel, read,
    replay, scoring_reader, source_u, write,
)
from .r168_shared_trainable import energy, solve
from .simulator_inversion import expected_noise_power
from .simulator_joint_restorer import SimulatorAction


MODES = ("raw", "exact_a_no_edit", "expected_power", "realized_power",
         "repeat_iq", "repeat_oracle_dose", "exact_subtract")
DIAGNOSTICS = ("observation_nmse", "output_nmse", "relative_edit_rms")
SEED = 2026120766


def half_correlations(y, periods):
    """Fit on the first half and check shifted agreement in the second half."""
    half = y.shape[-1] // 2
    t = torch.arange(half, device=y.device)
    later = t + periods[:, None]
    valid = later < half
    idx = later.clamp(max=half - 1)
    segments = y.reshape(len(y), 2, half)
    left = segments[:, :, None, :] * valid
    right = segments[:, :, idx] * valid
    power = left.abs().square().sum(-1) * right.abs().square().sum(-1)
    return (left.conj() * right).sum(-1) / power.clamp_min(1e-12).sqrt()


def repeat_edit(y, side):
    """Gather a leave-one-repeat reference in the native frame."""
    periods = (torch.tensor([1024], device=y.device) if side == "lora"
               else torch.arange(8, 65, device=y.device))
    first, second = half_correlations(y, periods).unbind(1)
    best = first.abs().argmax(-1, keepdim=True)
    period = periods[best]
    fit, check = first.gather(1, best), second.gather(1, best)
    phase = fit / fit.abs().clamp_min(1e-6)
    confidence = fit.abs().minimum((phase.conj() * check).real).clamp(0., 1.)
    t = torch.arange(y.shape[-1], device=y.device).expand_as(y.real)
    bins = t % period
    angle = phase.angle() * (t // period)
    rotation = torch.polar(torch.ones_like(angle), angle)
    aligned = y * rotation.conj()
    # CUDA scatter_add for complex inputs is unavailable in the N607 Torch version.
    empty = torch.zeros_like(y.real)
    total = torch.complex(empty.scatter_add(1, bins, aligned.real),
                          empty.scatter_add(1, bins, aligned.imag))
    counts = empty.scatter_add(1, bins, torch.ones_like(y.real))
    template = (total.gather(1, bins) - aligned) / (counts.gather(1, bins) - 1)
    return y - template * rotation, confidence


def correction_doses(y, candidate, confidence, reference=None):
    edit_ratio = (energy(candidate) / energy(y).clamp_min(1e-12)).sqrt()
    limit = (.25 / edit_ratio.clamp_min(1e-6)).clamp(max=1.)
    iq_dose = .5 * ((confidence - .45) / .45).clamp(0., 1.) * (edit_ratio >= .08) * limit
    if reference is None:
        return iq_dose
    oracle_dose = ideal_dose(candidate, y - reference, (-1,))[:, None].minimum(limit)
    return iq_dose, oracle_dose


@torch.no_grad()
def smoke(rt, side):
    packets, _, _ = source_u(rt, side, 1)
    y = iq(packets[:BATCH])
    candidate, confidence = repeat_edit(y, side)
    modified = y - candidate * correction_doses(y, candidate, confidence)
    if modified.shape != y.shape:
        raise ValueError("Repeat correction changed native IQ length")
    classify(scoring_reader(rt, side), modified.repeat(len(MODES), 1), side)
    print("REAL_CHECKPOINT_NO_QUERY_SMOKE_PASS", side, y.shape[-1], flush=True)


@torch.no_grad()
def predict(rt, side):
    root, project = Path(rt["run_root"]), Path(rt["project"])
    reader = scoring_reader(rt, side)
    ids, rx, day = panel(project, side)
    original, render = replay.replay_inputs(project, side, ids, rx, day, with_action=True)
    decisions, metrics, gates = [], [], []
    for view in VIEWS:
        labels, stats, edit_meta = [], [], []
        for start in range(0, len(ids), BATCH):
            values, powers = [], []
            for i in range(start, min(start + BATCH, len(ids))):
                traced = None if view == "clean" else render(i, view)
                values.append(evaluation_case(original[i], view, lambda: traced, side))
                powers.append(0. if traced is None else expected_noise_power(traced[5], traced[6], traced[3]))
            x, y, z = (iq(np.stack([row[i] for row in values])) for i in range(3))
            action = SimulatorAction.pack([row[3] for row in values], y.device)
            zero = y.real.new_zeros((len(y), 1))
            expected = y.real.new_tensor(powers)[:, None]
            realized = energy(y - z)
            candidate, confidence = repeat_edit(y, side)
            dose, oracle = correction_doses(y, candidate, confidence, z)
            iq_edit, reference_edit = y - dose * candidate, y - oracle * candidate
            observations = y, y, y, y, iq_edit, reference_edit, z
            outputs = (y, solve(y, action, zero), solve(y, action, expected),
                       solve(y, action, realized), solve(iq_edit, action, zero),
                       solve(reference_edit, action, zero), solve(z, action, zero))
            labels.append(classify(reader, torch.cat(outputs), side).reshape(len(MODES), len(y)))
            stats.append(torch.stack([
                torch.cat((energy(measurement - z) / energy(z).clamp_min(1e-7),
                           energy(result - x) / energy(x).clamp_min(1e-7),
                           (energy(measurement - y) / energy(y).clamp_min(1e-7)).sqrt()), -1)
                for measurement, result in zip(observations, outputs, strict=True)
            ]).cpu().numpy())
            edit_meta.append(torch.cat((confidence, dose, oracle), -1).cpu().numpy())
        decisions.append(np.concatenate(labels, axis=1))
        metrics.append(np.concatenate(stats, axis=1))
        gates.append(np.concatenate(edit_meta))
        print("SOURCE_VIEW_FROZEN", side, view, len(ids), flush=True)
    with (root / side / "predictions.npz").open("xb") as out:
        np.savez(out, ids=ids, rx=rx, day=day, decisions=decisions, metrics=metrics, gates=gates)


def score(rt):
    from .unified_inherited_v_truth import source_truth

    root, project = Path(rt["run_root"]), Path(rt["project"])
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or read(root / "state.json")["status"] != "PREDICTIONS_FROZEN":
        raise ValueError("Require frozen predictions and a separate CPU scorer")
    tables = {}
    for side in SIDES:
        with np.load(root / side / "predictions.npz", allow_pickle=False) as frozen:
            ids, rx, day, labels, metrics, gates = (frozen[k] for k in
                ("ids", "rx", "day", "decisions", "metrics", "gates"))
        shape = (len(VIEWS), len(MODES), len(ids))
        if (labels.shape != shape or metrics.shape != (*shape, len(DIAGNOSTICS))
                or gates.shape != (len(VIEWS), len(ids), 3)
                or not np.isfinite(metrics).all() or not np.isfinite(gates).all()
                or not all(np.array_equal(a, b) for a, b in zip((ids, rx, day), panel(project, side), strict=True))):
            raise ValueError(f"Incomplete or mismatched fixed source panel for {side}")
        tables[side] = ids, rx, labels, metrics, gates
    results = {}
    rng = np.random.default_rng(SEED)
    for side, (ids, rx, labels, metrics, gates) in tables.items():
        hits = labels == source_truth(project, side, ids, rx)
        strata = [np.flatnonzero(rx == key) for key in np.unique(rx)]
        draws = np.concatenate([rng.choice(row, (2000, len(row))) for row in strata], axis=1)

        def summarize(rows):
            actual, diagnostic = hits[rows], metrics[rows]
            modes = {}
            for j, mode in enumerate(MODES):
                delta = actual[:, j].astype(np.int8) - actual[:, 1]
                ci = np.quantile(100 * delta.mean(0)[draws].mean(-1), [.025, .975])
                values = diagnostic[:, j]
                modes[mode] = dict(correct=int(actual[:, j].sum()), net=int(delta.sum()),
                                   fixed=int((delta > 0).sum()), harmed=int((delta < 0).sum()),
                                   ci95_pp=ci.tolist(),
                                   median=dict(zip(DIAGNOSTICS, np.median(values, axis=(0, 1)).tolist())),
                                   edit_p90=float(np.quantile(values[..., 2], .9)),
                                   edited=int((values[..., 2] > 0).sum()))
            confidence, dose, oracle = np.median(gates[rows], axis=(0, 1))
            return dict(n=int(actual.shape[0] * actual.shape[-1]), modes=modes,
                        confidence=float(confidence), iq_dose=float(dose), oracle_dose=float(oracle))

        results[side] = dict(cases={name: summarize([i]) for i, name in enumerate(VIEWS)},
                             practical=summarize(slice(1, None)))
    write(root / "scores.json", dict(status="SOURCE_SCORED", truth_last=True, target_reads=0, results=results))
    print("DENOISE_ATTRIBUTION_TRUTH_LAST_COMPLETE", len(SIDES), len(VIEWS), len(MODES), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("dispatch", "smoke", "predict", "score"))
    parser.add_argument("runtime", type=Path)
    parser.add_argument("side", nargs="?", choices=SIDES)
    args = parser.parse_args()
    rt = read(args.runtime)
    if args.stage == "dispatch":
        dispatch(args.runtime, rt, pre_prediction_stage="smoke")
    elif args.stage == "score":
        score(rt)
    else:
        bind_simulator(rt)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        {"smoke": smoke, "predict": predict}[args.stage](rt, args.side)


if __name__ == "__main__":
    main()
