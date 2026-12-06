"""Measure stage-specific gain and solver effects with frozen source-only models."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
from unittest.mock import patch

import numpy as np
import torch

from experiments.cric_dura_comparison.io import tensor
from . import observation_gain_clean_source as protocol
from .observation_gain import equal_edit, load_observation_restorer


RUN = "20261206-diagnostic-local-coupling-lora-wisig-s2026120541-r94"
PARENT = "20261206-phase1-local-waveform-lora-wisig-s2026120541-r92"
MODULE = "experiments.pamf_lora_main.observation_gain_local_coupling_probe"
read, write, atomic, shared = protocol.read, protocol.write, protocol.atomic, protocol.shared
ARMS = ("local025", "local100")
MODES = ("full", "gain_off", "physics_off", "first_gain_off", "second_gain_off",
         "fixed_rms", "fixed_equal", "learned_equal")
CONTRASTS = ("gain_off", "physics_off", "first_gain_off", "second_gain_off")



def spec(runtime):
    rt = read(runtime)
    project, root = Path(rt["project"]), Path(rt["run_root"])
    if rt["run_id"] != RUN or root != project / "runs" / RUN:
        raise ValueError("Expected the immutable source coupling diagnostic")
    parent = project / "releases" / f"{PARENT}-release" / "runtime.json"
    parent_rt, _, parent_root, cfg = protocol.spec(parent)
    parent_state = read(parent_root / "state.json")
    if (parent_rt["run_id"] != PARENT or parent_state.get("status") != "SOURCE_SCORED"
            or parent_state.get("target_reads") != 0):
        raise ValueError("Expected the frozen source-only parent")
    return rt, project, root, parent_rt, parent_root, cfg


def without_stage_gain(model, raw, disabled_stage):
    calls = 0
    estimate = model.stage.noise

    def stage_noise(*args, **kwargs):
        nonlocal calls
        direction, noise = estimate(*args, **kwargs)
        disable = calls == disabled_stage
        calls += 1
        return direction, torch.zeros_like(noise) if disable else noise

    with patch.object(model.stage, "noise", side_effect=stage_noise):
        result = model._restore(raw, capture=True)
    if calls != 2:
        raise ValueError("Expected two sequential observation-gain updates")
    return result


def coupling_readouts(model, raw):
    full = model._restore(raw, capture=True, transport=True)
    controls = (model._restore(raw, gain_mode="off", capture=True),
                model._restore(raw, physics_off=True, capture=True),
                without_stage_gain(model, raw, 0), without_stage_gain(model, raw, 1))
    fixed = model._restore(raw, gain_mode="fixed_rms").restored
    waves = (full.restored, *(control.restored for control in controls), fixed,
             *equal_edit(raw, fixed, full.restored))
    transport = torch.stack([stage.transport for stage in full.stages])
    trajectory = torch.stack([protocol.original.trajectory_changes(raw, full, control) for control in controls])
    return waves, transport, trajectory


@torch.no_grad()
def predict(runtime, side):
    rt, project, root, parent_rt, parent_root, cfg = spec(runtime)
    shared.prior.base.numerical_policy()
    protocol.verify_weights(parent_root, side, parent_rt, cfg)
    source, source_ids, _ = shared.source_access(rt, project, side)
    ids, rx, day, old, *_ = protocol.frozen(parent_rt, project, parent_root, cfg, side)
    all_ids, *_ = shared.prior.previous.combined_controls(project, side)
    selected = np.flatnonzero(np.isin(all_ids, ids))
    if not np.array_equal(all_ids[selected], ids):
        raise ValueError("Parent source-V physical rows differ")
    contract = shared.overlap.v_contract(rt, side, all_ids)
    cache = project / "runs" / shared.overlap.RUN / side / "source-v-branches"
    indices = tensor(selected.astype(np.int64, copy=False), "cpu")
    reader = shared.route.joint.source_teacher(rt, side, differentiable=False)
    models = [load_observation_restorer(parent_root / side / arm / "model.pt", "cuda") for arm in ARMS]
    smoke = shared.source_iq_tensor(protocol.original.packets(source, source_ids[:2], side), "cuda")

    def assess(raw, model):
        waves, transport, trajectory = coupling_readouts(model, raw)
        logits = [reader(wave) for wave in waves]
        expected = (len(raw), shared.prior.lag.parent.gain.validation.CLASSES_PER_SIDE[side])
        if any(value.shape != expected or not bool(value.isfinite().all()) for value in logits):
            raise FloatingPointError("Invalid frozen-reader scores")
        if any(not bool(value.isfinite().all()) for value in (*waves, transport, trajectory)):
            raise FloatingPointError("Nonfinite source diagnostics")
        # The registered N607 torch/NumPy versions do not support the tensor bridge.
        return (np.asarray(torch.stack(logits).argmax(-1).tolist(), dtype=np.int16),
                np.asarray(transport.tolist(), dtype=np.float32),
                np.asarray(trajectory.tolist(), dtype=np.float32))

    for model in models:
        assess(smoke, model)
    print("REAL_CHECKPOINT_NO_QUERY_SMOKE_PASS", side, flush=True)
    decisions, transport, trajectory = [], [], []
    for scene_index, scene in enumerate(protocol.original.VIEWS):
        frame = shared.overlap.load_scene(cache / f"{scene}.pt", contract, scene, "cpu")
        observed = frame.received[indices].to("cuda")
        decision_batches, transport_batches, trajectory_batches = [], [], []
        for raw in observed.split(shared.prior.stage.BATCH[side]):
            d, t, p = zip(*(assess(raw, model) for model in models), strict=True)
            decision_batches.append(np.stack(d))
            transport_batches.append(np.stack(t))
            trajectory_batches.append(np.stack(p))
        scene_decisions = np.concatenate(decision_batches, axis=-1)
        if not np.array_equal(scene_decisions[:, 0], old[scene_index, :, protocol.READOUTS.index("final")]):
            raise ValueError("Full forward predictions differ from the frozen r92 panel")
        decisions.append(scene_decisions)
        transport.append(np.concatenate(transport_batches, axis=-2))
        trajectory.append(np.concatenate(trajectory_batches, axis=-2))
        print("COUPLING_SOURCE_PREDICTED", side, scene, len(ids), flush=True)
    folder = root / side
    with (folder / "predictions.npz").open("xb") as stream:
        np.savez(stream, ids=ids, rx=rx, day=day, decisions=np.stack(decisions),
                 transport=np.stack(transport), trajectory=np.stack(trajectory))
    write(folder / "prediction.json", dict(status="PREDICTIONS_FROZEN", count=len(ids),
          code_commit=rt["code_commit"], parent=PARENT, cases=list(protocol.original.VIEWS),
          models=list(ARMS), modes=list(MODES), source_truth_reads=0, target_reads=0))


def frozen(rt, root, side):
    proof = read(root / side / "prediction.json")
    expected = dict(status="PREDICTIONS_FROZEN", count=600, code_commit=rt["code_commit"], parent=PARENT,
                    cases=list(protocol.original.VIEWS), models=list(ARMS), modes=list(MODES), source_truth_reads=0, target_reads=0)
    if any(proof.get(k) != v for k, v in expected.items()):
        raise ValueError("Incomplete same-weight prediction frame")
    with np.load(root / side / "predictions.npz", allow_pickle=False) as saved:
        ids, rx, day, decisions, transport, trajectory = (saved[k] for k in ("ids", "rx", "day", "decisions", "transport", "trajectory"))
    if (decisions.shape != (3, len(ARMS), len(MODES), 600) or transport.shape != (3, len(ARMS), 2, 600, 4)
            or trajectory.shape != (3, len(ARMS), len(CONTRASTS), 2, 600, 5)):
        raise ValueError("Unexpected prediction shape")
    return ids, rx, day, decisions, transport, trajectory


def score(runtime):
    from .unified_inherited_v_truth import source_truth

    rt, project, root, parent_rt, _, cfg = spec(runtime)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or read(root / "state.json")["status"] != "PREDICTIONS_FROZEN":
        raise ValueError("Truth-side scoring must follow both frozen source predictions")
    matrices = {side: frozen(rt, root, side) for side in shared.WIDTH}
    labels = (*protocol.original.CONTROLS, *protocol.original.READOUTS)
    for side, (ids, rx, day, decisions, transport, trajectory) in matrices.items():
        c_ids, c_rx, c_day, controls, *_ = protocol.original_predictions(parent_rt, project, side, cfg)
        if any(not np.array_equal(a, b) for a, b in zip((ids, rx, day), (c_ids, c_rx, c_day), strict=True)):
            raise ValueError("Frozen controls use a different source-V panel")
        truth = source_truth(project, side, ids, rx)
        rng = np.random.default_rng(2026120315)
        cells = [np.flatnonzero(rx == x) for x in np.unique(rx)]
        draws = np.concatenate([rng.choice(cell, (1500, len(cell))) for cell in cells], axis=1)
        result = {}
        for index, name in enumerate(ARMS):
            rows = {}
            for mode, readout in zip(MODES[1:-1], range(1, len(MODES) - 1), strict=True):
                after = decisions[:, index, readout] == truth
                base_mode = "learned_equal" if mode == "fixed_equal" else "full"
                before = decisions[:, index, MODES.index(base_mode)] == truth
                cases = {}
                for scene, selection in [(label, slice(i, i + 1)) for i, label in enumerate(protocol.original.VIEWS)] + [("hard", slice(1, 3))]:
                    a, b = after[selection], before[selection]
                    delta = (a.astype(np.int8) - b.astype(np.int8)).mean(axis=0)
                    cases[scene] = dict(**shared.count_delta(a.reshape(-1), b.reshape(-1)),
                                        accuracy_percent=float(a.mean() * 100),
                                        ci95_pp=np.quantile(delta[draws].mean(1) * 100, [.025, .975]).tolist())
                comparison = {}
                for i, scene in enumerate(protocol.original.VIEWS):
                    by_control = {}
                    for control in protocol.original.CONTROLS:
                        b = controls[i, labels.index(control)] == truth
                        a = after[i]
                        delta = a.astype(np.int8) - b.astype(np.int8)
                        by_control[control] = dict(**shared.count_delta(a, b),
                            control_accuracy_percent=float(b.mean() * 100),
                            ci95_pp=np.quantile(delta[draws].mean(1) * 100, [.025, .975]).tolist())
                    groups = {}
                    for kind, identifiers in (("receiver", rx), ("transmitter", truth), ("day", day)):
                        groups[kind] = {}
                        for group in np.unique(identifiers):
                            mask = identifiers == group
                            group_controls = {control: int((controls[i, labels.index(control)][mask] == truth[mask]).sum())
                                              for control in protocol.original.CONTROLS}
                            best = max(group_controls, key=group_controls.get)
                            groups[kind][str(group)] = dict(n=int(mask.sum()), correct=int(after[i][mask].sum()),
                                                           best_control=best, best_control_correct=group_controls[best])
                    comparison[scene] = dict(controls=by_control, groups=groups)
                rows[mode] = dict(base_mode=base_mode, vs_trained=cases, strong_controls=comparison)
            result[name] = dict(comparisons=rows, mechanism={scene: {
                "transport_columns": list(protocol.original.TRANSPORT),
                "transport_stage_by_column_p50": np.median(transport[i, index], axis=-2).tolist(),
                "trajectory_columns": list(protocol.original.TRAJECTORY_COLUMNS),
                "trajectory_vs_full_stage_by_column_p50": {
                    label: np.median(trajectory[i, index, k], axis=-2).tolist()
                    for k, label in enumerate(CONTRASTS)
                },
            } for i, scene in enumerate(protocol.original.VIEWS)})
        write(root / side / "source-scores.json", dict(status="SOURCE_SCORED", truth_last=True,
             target_reads=0, matched_source_v_count=len(ids), results=result))


def child(runtime, root, stage, side=None, gpu=None):
    argv = [sys.executable, "-u", "-m", MODULE, stage, str(runtime)]
    folder = root
    if side is not None:
        argv.append(side)
        folder /= side
    if gpu is not None and shared.free_memory().get(gpu, 0) < shared.MIN_FREE_MIB[side]:
        raise RuntimeError("GPU below registered free-memory floor")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="" if gpu is None else str(gpu), OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
    with (folder / f"{stage}.log").open("x", encoding="utf-8") as log:
        process = subprocess.Popen(argv, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        print("WORKER", stage, side, process.pid, gpu, flush=True)
        if process.wait():
            raise RuntimeError(f"{stage} {side} failed; inspect its log")


def dispatch(runtime):
    rt, project, root, *_ = spec(runtime)
    if set(rt["gpus"]) != set(shared.WIDTH) or len(set(rt["gpus"].values())) != 2:
        raise ValueError("Expected one distinct registered GPU per side")
    root.mkdir()
    for side in rt["gpus"]:
        (root / side).mkdir()
    atomic(root / "state.json", dict(status="RUNNING", target_reads=0))
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs = [pool.submit(child, runtime, root, "predict", side, gpu) for side, gpu in rt["gpus"].items()]
            for job in jobs:
                job.result()
        for side in rt["gpus"]:
            frozen(rt, root, side)
        atomic(root / "state.json", dict(status="PREDICTIONS_FROZEN", target_reads=0))
        child(runtime, root, "score")
    except (OSError, ValueError, RuntimeError) as exc:
        atomic(root / "state.json", dict(status="TECHNICAL_FAILURE", reason=str(exc), target_reads=0))
        raise
    atomic(root / "state.json", dict(status="SOURCE_SCORED", truth_last=True, target_reads=0))


def publish(repo, output, context, ssh_config):
    from .publish import release, release_commit

    ctx = read(context)
    rt = {key: ctx[key] for key in ("project", "python", "frozen_sources", "gpus")}
    project = PurePosixPath(rt["project"])
    rt.update(run_id=RUN, code_commit=release_commit(repo), runner=MODULE,
              run_root=str(project / "runs" / RUN), release_root=str(project / "releases" / f"{RUN}-release"))
    release(repo, output, rt, ssh_config, archive_extras=("tools/r17_activation_factorization.py",))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for action in ("dispatch", "predict", "score", "publish"):
        command = sub.add_parser(action)
        if action == "publish":
            for option in ("repo", "output", "context", "ssh-config"):
                command.add_argument("--" + option, type=Path, required=True)
        else:
            command.add_argument("runtime", type=Path)
            if action == "predict":
                command.add_argument("side", choices=tuple(shared.WIDTH))
    options = vars(parser.parse_args())
    action = options.pop("action")
    dict(dispatch=dispatch, predict=predict, score=score, publish=publish)[action](**options)
