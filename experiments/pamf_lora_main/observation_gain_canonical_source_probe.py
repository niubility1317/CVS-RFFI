"""Evaluate fixed same-weight discrete timing readouts on source-only paired IQ."""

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
from .observation_gain import load_observation_restorer, rms


RUN = "20261206-diagnostic-canonical-source-lora-wisig-s2026120541-r89"
PARENT = "20261206-phase1-overlap-noise-lora-wisig-s2026120541-r83"
BASE = "20261206-phase1-hard-timing-lora-wisig-s2026120541-r75"
MODULE = "experiments.pamf_lora_main.observation_gain_canonical_source_probe"
read, write, atomic, shared = protocol.read, protocol.write, protocol.atomic, protocol.shared


def spec(runtime):
    rt = read(runtime)
    project, root = Path(rt["project"]), Path(rt["run_root"])
    if rt["run_id"] != RUN or root != project / "runs" / RUN:
        raise ValueError("Expected the immutable discrete-timing diagnostic")
    parent = project / "releases" / f"{PARENT}-release" / "runtime.json"
    parent_rt, _, parent_root, cfg = protocol.spec(parent)
    if parent_rt["run_id"] != PARENT or read(parent_root / "state.json")["status"] != "SOURCE_SCORED":
        raise ValueError("Expected the frozen source-only parent")
    return rt, project, root, parent_rt, parent_root, cfg


def coordinate_readouts(model, raw):
    actions = []
    original = model.receive_action
    def record(*args, **kwargs):
        action = original(*args, **kwargs)
        actions.append(action)
        return action
    with patch.object(model, "receive_action", side_effect=record):
        result = model._restore(raw, capture=True)
    if len(actions) != 1:
        raise ValueError("Expected one learned receive action")
    state = result.stages[-1].trajectory[2]
    scale = rms(raw)
    return result.restored, state, actions[0].apply(state / scale) * scale


@torch.no_grad()
def predict(runtime, side):
    rt, project, root, parent_rt, parent_root, cfg = spec(runtime)
    shared.prior.base.numerical_policy()
    protocol.verify_weights(parent_root, side, parent_rt, cfg)
    base_rt, _, base_root, base_cfg = protocol.spec(project / "releases" / f"{BASE}-release" / "runtime.json")
    if read(base_root / "state.json").get("status") != "SOURCE_SCORED":
        raise ValueError("Expected frozen same-side base")
    protocol.verify_weights(base_root, side, base_rt, base_cfg)
    source, source_ids, _ = shared.source_access(rt, project, side)
    ids, rx, day, old, *_ = protocol.frozen(parent_rt, project, parent_root, cfg, side)
    base_ids, base_rx, base_day, base_old, *_ = protocol.frozen(base_rt, project, base_root, base_cfg, side)
    if any(not np.array_equal(a, b) for a, b in zip((ids, rx, day), (base_ids, base_rx, base_day), strict=True)):
        raise ValueError("Base and parent source-V panels differ")
    all_ids, *_ = shared.prior.previous.combined_controls(project, side)
    selected = np.flatnonzero(np.isin(all_ids, ids))
    if not np.array_equal(all_ids[selected], ids):
        raise ValueError("Parent source-V physical rows differ")
    contract = shared.overlap.v_contract(rt, side, all_ids)
    cache = project / "runs" / shared.overlap.RUN / side / "source-v-branches"
    indices = tensor(selected.astype(np.int64, copy=False), "cpu")
    reader = shared.route.joint.source_teacher(rt, side, differentiable=False)
    models = {"r75_hard05": load_observation_restorer(base_root / side / "hard05" / "model.pt", "cuda"),
              **{name: load_observation_restorer(parent_root / side / name / "model.pt", "cuda")
                 for name in ("overlap025", "overlap100")}}
    smoke = shared.source_iq_tensor(protocol.original.packets(source, source_ids[:2], side), "cuda")
    for model in models.values():
        for wave in coordinate_readouts(model, smoke):
            logits = reader(wave)
            if (not bool(wave.isfinite().all()) or not bool(logits.isfinite().all()) or
                    logits.shape != (2, shared.prior.lag.parent.gain.validation.CLASSES_PER_SIDE[side])):
                raise FloatingPointError("Invalid no-query real-checkpoint smoke")
    print("REAL_CHECKPOINT_NO_QUERY_SMOKE_PASS", side, flush=True)
    decisions = []
    for scene_index, scene in enumerate(protocol.original.VIEWS):
        frame = shared.overlap.load_scene(cache / f"{scene}.pt", contract, scene, "cpu")
        observed = frame.received[indices].to("cuda")
        batches = []
        for raw in observed.split(shared.prior.stage.BATCH[side]):
            waves = []
            for model in models.values():
                waves.extend(coordinate_readouts(model, raw))
            labels = []
            for wave in waves:
                logits = reader(wave)
                if (not bool(wave.isfinite().all()) or not bool(logits.isfinite().all()) or
                        logits.shape != (len(raw), shared.prior.lag.parent.gain.validation.CLASSES_PER_SIDE[side])):
                    raise FloatingPointError("Invalid no-query restored IQ or frozen reader output")
                labels.append(logits.argmax(-1))
            labels = torch.stack(labels).reshape(3, 3, len(raw))
            batches.append(np.asarray(labels.cpu().tolist()))
        values = np.concatenate(batches, axis=-1)
        expected = np.concatenate((base_old[scene_index, :1, protocol.READOUTS.index("final")],
                                   old[scene_index, :, protocol.READOUTS.index("final")]), axis=0)
        if not np.array_equal(values[:, 0], expected):
            raise ValueError("Frozen original decisions differ from the parent source panel")
        decisions.append(values)
        print("CANONICAL_SOURCE_PREDICTED", side, scene, len(ids), flush=True)
    folder = root / side
    with (folder / "predictions.npz").open("xb") as stream:
        np.savez(stream, ids=ids, rx=rx, day=day, decisions=np.stack(decisions))
    write(folder / "prediction.json", dict(status="PREDICTIONS_FROZEN", count=len(ids),
          code_commit=rt["code_commit"], parent=PARENT, cases=list(protocol.original.VIEWS),
          models=list(models), modes=["trained_timing", "canonical_state", "estimated_action"], source_truth_reads=0, target_reads=0))


def frozen(rt, root, side):
    proof = read(root / side / "prediction.json")
    expected = dict(status="PREDICTIONS_FROZEN", count=600, code_commit=rt["code_commit"], parent=PARENT,
                    cases=list(protocol.original.VIEWS), models=["r75_hard05", "overlap025", "overlap100"],
                    modes=["trained_timing", "canonical_state", "estimated_action"], source_truth_reads=0, target_reads=0)
    if any(proof.get(k) != v for k, v in expected.items()):
        raise ValueError("Incomplete same-weight prediction frame")
    with np.load(root / side / "predictions.npz", allow_pickle=False) as saved:
        ids, rx, day, decisions = (saved[k] for k in ("ids", "rx", "day", "decisions"))
    if decisions.shape != (3, 3, 3, 600):
        raise ValueError("Unexpected prediction shape")
    return ids, rx, day, decisions


def score(runtime):
    from .unified_inherited_v_truth import source_truth

    rt, project, root, parent_rt, _, cfg = spec(runtime)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or read(root / "state.json")["status"] != "PREDICTIONS_FROZEN":
        raise ValueError("Truth-side scoring must follow both frozen source predictions")
    matrices = {side: frozen(rt, root, side) for side in shared.WIDTH}
    labels = (*protocol.original.CONTROLS, *protocol.original.READOUTS)
    for side, (ids, rx, day, decisions) in matrices.items():
        c_ids, c_rx, c_day, controls, *_ = protocol.original_predictions(parent_rt, project, side, cfg)
        if any(not np.array_equal(a, b) for a, b in zip((ids, rx, day), (c_ids, c_rx, c_day), strict=True)):
            raise ValueError("Frozen controls use a different source-V panel")
        truth = source_truth(project, side, ids, rx)
        rng = np.random.default_rng(2026120315)
        cells = [np.flatnonzero(rx == x) for x in np.unique(rx)]
        draws = np.concatenate([rng.choice(cell, (1500, len(cell))) for cell in cells], axis=1)
        result = {}
        for index, name in enumerate(("r75_hard05", "overlap025", "overlap100")):
            before = decisions[:, index, 0] == truth
            rows = {}
            for mode, readout in (("canonical_state", 1), ("estimated_action", 2)):
                after = decisions[:, index, readout] == truth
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
                rows[mode] = dict(vs_trained=cases, strong_controls=comparison)
            result[name] = rows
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
