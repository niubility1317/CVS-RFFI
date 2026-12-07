"""Frozen, same-packet R168 operator, observation and precision interventions."""

import argparse
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from .r168_shared_source_run import (
    BATCH, SIDES, VIEWS, atomic, bind_simulator, classify, evaluation_case, iq, panel, probes, read,
    replay, scoring_reader, shared, write,
)
from .r168_shared_trainable import PATHS, SharedRestorer, energy, solve
from .simulator_joint_restorer import SimulatorAction


PARENT = "20261207-diagnostic-r168-shared-iq-lora-wisig-s2026120722-r01"
PARENT_COMMIT = "cf028b72ac8c46741c7e643178d82ae6467597cf"
SEED = 2026120733
MODES = ("raw", "only_exact_subtract", "exact_both", "learned_action_exact_subtract",
         "exact_action_learned_subtract", "learned_both_zero_variance", "deployed",
         "learned_action_no_mirror", "learned_action_no_clock", "learned_action_calibrated")
PARENT_MODES = {"raw":0, "only_exact_subtract":1, "exact_both":2,
                "learned_action_exact_subtract":3, "deployed":4}


def fit_multiplier(predicted, target):
    axes = tuple(range(1, predicted.ndim))
    numerator = (predicted.conj() * target).sum(axes)
    denominator = predicted.abs().square().sum(axes).clamp_min(1e-12)
    return numerator / denominator


def per_packet_nmse(value, target):
    flat_value, flat_target = value.flatten(1), target.flatten(1)
    return ((energy(flat_value - flat_target) / energy(flat_target).clamp_min(1e-12)).flatten())


def intervention(raw, exact_signal, exact_action, model, bank):
    estimated = model.estimate(raw)
    action, lowered, variance = estimated
    denoised = raw - (raw - exact_signal)
    zero = raw.real.new_zeros((len(raw), 1))
    parent_probe = torch.stack([exact_action.apply(p) for p in bank.unbind(1)], 1)
    new_probe = torch.stack([action.apply(p) for p in bank.unbind(1)], 1)
    scale = fit_multiplier(new_probe[:, :2], parent_probe[:, :2])[:, None]
    calibrated = action._replace(identity=scale * action.identity,
                                 direct=scale[:, None] * action.direct, image=scale[:, None] * action.image)
    no_mirror = action._replace(image=torch.zeros_like(action.image))
    features, _, control = model.encode(raw)
    clock, delays, scalars, taps = control.split((3, PATHS, 4, 4 * PATHS), -1)
    # Disable the common timing offset, sample clock, and global phase terms.
    quiet_scalar = torch.cat((torch.zeros_like(scalars[:, :1]), scalars[:, 1:]), -1)
    no_clock = model.compile_action(raw, torch.cat((torch.zeros_like(clock), delays, quiet_scalar, taps), -1),
                                    model.raw_action(features))
    waves = (
        raw, denoised, solve(denoised, exact_action, zero), solve(denoised, action, zero),
        solve(lowered, exact_action, zero), solve(lowered, action, zero), solve(lowered, action, variance),
        solve(denoised, no_mirror, zero), solve(denoised, no_clock, zero),
        solve(denoised, calibrated, zero),
    )
    # Estimate scalar on broadband probes and assess it on independent band-shaped probes.
    stats = dict(
        raw_obs_nmse=per_packet_nmse(raw, denoised),
        learned_obs_nmse=per_packet_nmse(lowered, denoised),
        edit_rel_rms=(energy(lowered - raw) / energy(raw).clamp_min(1e-12)).sqrt().flatten(),
        raw_learned_probe_nmse=per_packet_nmse(new_probe[:, 2:], parent_probe[:, 2:]),
        scalar_calibrated_probe_nmse=per_packet_nmse(scale[:, :, None] * new_probe[:, 2:], parent_probe[:, 2:]),
    )
    if not all(torch.isfinite(item).all() for item in (*waves, *stats.values())):
        raise FloatingPointError("Nonfinite effect in the frozen diagnostic")
    return waves, stats


def source_checkpoint(rt):
    parent = Path(rt["project"]) / "runs" / PARENT
    if read(parent / "state.json") != dict(status="SOURCE_SCORED", truth_last=True, target_reads=0):
        raise ValueError("Expected the completed frozen source diagnostic")
    fit = read(parent / "fit.json")
    if (fit["status"], fit["commit"], fit["source_v_reads"], fit["source_truth_reads"], fit["target_reads"]) != (
            "WEIGHTS_FROZEN", PARENT_COMMIT, 0, 0, 0):
        raise ValueError("Wrong parent checkpoint or source training contract")
    return parent


@torch.no_grad()
def predict(rt, side):
    bind_simulator(rt)
    project, root = Path(rt["project"]), Path(rt["run_root"])
    parent = source_checkpoint(rt)
    model = SharedRestorer().cuda().eval()
    model.load_state_dict(torch.load(parent / "models" / "shared" / "model.pt", weights_only=True))
    source, uids, _ = shared.source_access(rt, project, side)
    reader = scoring_reader(rt, side)
    smoke = iq(replay.protocol.original.packets(source, uids[:2], side))
    classify(reader, model(smoke), side)
    print("REAL_FROZEN_NO_QUERY_SMOKE_PASS", side, smoke.shape[-1], flush=True)

    ids, rx, day = panel(project, side)
    with np.load(parent / f"{side}-predictions.npz", allow_pickle=False) as data:
        if not all(np.array_equal(left, data[key]) for left, key in zip((ids, rx, day), ("ids", "rx", "day"), strict=True)):
            raise ValueError("The frozen diagnostic must share the exact parent physical packets")
        previous = data["decisions"]
    clean, render = replay.replay_inputs(project, side, ids, rx, day, with_action=True)
    rng = np.random.default_rng(SEED)
    all_labels, all_stats = [], {}
    for scene_id, scene in enumerate(VIEWS):
        labels, measurements = [], {}
        for start in range(0, len(ids), BATCH):
            part = range(start, min(start+BATCH, len(ids)))
            cases = [evaluation_case(clean[i], scene, lambda i=i: render(i, scene), side) for i in part]
            raw, noiseless = (iq(np.stack([case[k] for case in cases])) for k in (1, 2))
            true = SimulatorAction.pack([case[3] for case in cases], raw.device)
            bank = iq(np.stack([probes(case[0], rng) for case in cases]))
            waves, stats = intervention(raw, noiseless, true, model, bank)
            labels.append(np.stack([classify(reader, wave, side) for wave in waves]))
            for key, value in stats.items():
                measurements.setdefault(key, []).extend(value.tolist())
        decisions = np.concatenate(labels, axis=1)
        for name, old_index in PARENT_MODES.items():
            if not np.array_equal(decisions[MODES.index(name)], previous[scene_id, old_index]):
                raise ValueError(f"Frozen baseline decisions changed for {side}/{scene}/{name}")
        all_labels.append(decisions)
        for key, values in measurements.items():
            all_stats.setdefault(key, []).append(values)
        print("ABLATION_FROZEN", side, scene, len(ids), flush=True)
    with (root / f"{side}.npz").open("xb") as saved:
        np.savez(saved, ids=ids, rx=rx, day=day, decisions=all_labels, **all_stats)


def summarize(hits, draws):
    columns = {name: hits[:, i] for i, name in enumerate(MODES)}
    comparison = {
        "replace_operator": ("learned_action_exact_subtract", "exact_both"),
        "replace_subtraction": ("exact_action_learned_subtract", "exact_both"),
        "both": ("learned_both_zero_variance", "exact_both"),
        "variance": ("deployed", "learned_both_zero_variance"),
        "remove_mirror": ("learned_action_no_mirror", "learned_action_exact_subtract"),
        "remove_clock": ("learned_action_no_clock", "learned_action_exact_subtract"),
        "calibrate_scalar": ("learned_action_calibrated", "learned_action_exact_subtract"),
    }
    contrasts = {}
    for name, (a, b) in comparison.items():
        change = columns[a].astype(np.int8) - columns[b]
        contrasts[name] = dict(net=int(change.sum()), fixed=int((change > 0).sum()), harmed=int((change < 0).sum()),
                               ci95_pp=np.quantile(change.mean(0)[draws].mean(-1)*100, [.025, .975]).tolist())
    return dict(count=int(hits.shape[0]*hits.shape[-1]),
                correct={name: int(x.sum()) for name, x in columns.items()}, contrasted=contrasts)


def score(rt):
    from .unified_inherited_v_truth import source_truth

    root = Path(rt["run_root"])
    project = Path(rt["project"])
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or read(root / "state.json")["status"] != "PREDICTIONS_FROZEN":
        raise ValueError("Both sides must be frozen before independent CPU source scoring")
    matrices = {}
    for side in SIDES:
        with np.load(root / f"{side}.npz", allow_pickle=False) as closed:
            data = {key: closed[key] for key in closed.files}
        ids, rx, day = (data[key] for key in ("ids", "rx", "day"))
        if not all(np.array_equal(a, b) for a,b in zip((ids, rx, day), panel(project, side), strict=True)):
            raise ValueError("Frozen packet matrix disagrees with registration")
        if data["decisions"].shape != (len(VIEWS), len(MODES), len(ids)):
            raise ValueError("Incomplete frozen decision matrix")
        matrices[side] = data
    rng = np.random.default_rng(SEED + 1)
    results = {}
    for side,data in matrices.items():
        ids, rx = data["ids"], data["rx"]
        truth = source_truth(project, side, ids, rx)
        hits = data["decisions"] == truth
        rows = [np.flatnonzero(rx == key) for key in np.unique(rx)]
        draws = np.concatenate([rng.choice(row, (2000, len(row))) for row in rows], axis=1)
        metrics = {name: value for name,value in data.items() if name not in ("ids", "rx", "day", "decisions")}
        results[side] = dict(
            scene={view: summarize(hits[i:i+1], draws) for i,view in enumerate(VIEWS)},
            six=summarize(hits[1:], draws),
            diagnostics={view:{name:float(np.median(value[i])) for name,value in metrics.items()}
                         for i,view in enumerate(VIEWS)},
        )
    write(root / "scores.json", dict(status="SOURCE_SCORED", truth_last=True, target_reads=0, results=results))
    print("CPU_TRUTH_LAST_COMPLETE", len(SIDES), len(VIEWS), len(MODES), flush=True)


def dispatch(runtime, rt):
    root = Path(rt["run_root"])
    root.mkdir()
    atomic(root / "state.json", dict(status="RUNNING", target_reads=0))
    try:
        for stage, side in (("predict","lora"),("predict","wisig"),("score",None)):
            if stage == "score":
                atomic(root / "state.json", dict(status="PREDICTIONS_FROZEN", target_reads=0))
            args = [rt["python"], "-u", "-m", rt["runner"], stage, str(runtime)]
            tag = stage
            if side:
                args.append(side)
                tag += "-" + side
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(rt["gpu"]) if side else "",
                       OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1")
            with (root / f"{tag}.log").open("x") as log:
                proc = subprocess.Popen(args, env=env, stdout=log, stderr=subprocess.STDOUT)
                print("WORKER", tag, proc.pid, env["CUDA_VISIBLE_DEVICES"], flush=True)
                if proc.wait():
                    raise RuntimeError(f"{tag} failed")
        atomic(root / "state.json", dict(status="SOURCE_SCORED", truth_last=True, target_reads=0))
    except (OSError, RuntimeError, ValueError) as exc:
        atomic(root / "state.json", dict(status="TECHNICAL_FAILURE", reason=str(exc), target_reads=0))
        raise


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("dispatch", "predict", "score"))
    p.add_argument("runtime", type=Path)
    p.add_argument("side", nargs="?", choices=SIDES)
    args = p.parse_args()
    rt = read(args.runtime)
    if args.stage == "dispatch":
        dispatch(args.runtime, rt)
    elif args.stage == "predict":
        predict(rt, args.side)
    else:
        score(rt)


if __name__ == "__main__":
    main()
