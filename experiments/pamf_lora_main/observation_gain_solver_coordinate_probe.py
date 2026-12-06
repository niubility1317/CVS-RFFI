"""Compare same-weight stage proposals and solver outputs in the observation frame."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
from typing import NamedTuple
from unittest.mock import patch

import numpy as np
import torch

from experiments.cric_dura_comparison.io import tensor
from . import observation_gain as restoration
from . import observation_gain_clean_source as protocol
from .observation_gain import load_observation_restorer, rms


RUN = "20261206-diagnostic-solver-coordinate-lora-wisig-s2026120541-r62"
PARENT = "20261206-phase1-expanded-schedule-lora-wisig-s2026120541-r61"
ATTRIBUTION_RUN = "20261207-diagnostic-stage-error-lora-wisig-s2026120541-r129"
MODULE = "experiments.pamf_lora_main.observation_gain_solver_coordinate_probe"
read, write, atomic, shared = protocol.read, protocol.write, protocol.atomic, protocol.shared


LEGACY_MODES = ("final", "stage1_prior", "stage1_solved", "stage2_prior")
TRAJECTORY = ("raw", "coarse", "stage1_prior", "stage1_solved", "stage2_prior", "final")
ATTRIBUTION_MODES = (*TRAJECTORY, "first_solve_off", "second_half_step")
TRANSITIONS = ("coarse", "first_prior", "first_solve", "second_prior", "second_solve")


class Diagnostic(NamedTuple):
    parent: str
    arms: tuple[str, ...]
    modes: tuple[str, ...]


def diagnostic(run):
    if run == RUN:
        return Diagnostic(PARENT, ("steps1280", "steps2560"), LEGACY_MODES)
    if run == ATTRIBUTION_RUN:
        return Diagnostic(protocol.CONTEXT_SCALE_RUN, ("context_blind", "context_center"), ATTRIBUTION_MODES)
    raise ValueError("Unknown stage diagnostic")


def spec(runtime):
    rt = read(runtime)
    project, root = Path(rt["project"]), Path(rt["run_root"])
    plan = diagnostic(rt["run_id"])
    if (root != project / "runs" / rt["run_id"]
            or Path(rt["release_root"]) != project / "releases" / f"{rt['run_id']}-release"):
        raise ValueError("Expected the immutable solver-coordinate diagnostic")
    parent = project / "releases" / f"{plan.parent}-release" / "runtime.json"
    parent_rt, _, parent_root, cfg = protocol.spec(parent)
    state = read(parent_root / "state.json")
    if parent_rt["run_id"] != plan.parent or (state["status"], state.get("truth_last"), state.get("target_reads")) != (
            "SOURCE_SCORED", True, 0):
        raise ValueError("Expected the frozen source-only parent")
    return rt, project, root, parent_rt, parent_root, cfg


def observation_waves(model, raw):
    """Read each physical-solve transition in the final output time frame."""
    run = model._restore(raw, capture=True)
    timing = model.timing(raw / rms(raw))
    if not model.config.get("observation_frame", False):
        raise ValueError("Expected observation-frame final output")
    return (run.restored, timing.apply(run.stages[0].trajectory[1]),
            timing.apply(run.stages[0].trajectory[2]), timing.apply(run.stages[1].trajectory[1]))


def attribution_waves(model, raw):
    """Use the actual hard timing and compare a counterfactual two-stage route."""
    run = model._restore(raw, capture=True)
    apply = run.timing.apply if model.config.get("observation_frame", False) else lambda wave: wave
    _, prior1, solved1 = run.stages[0].trajectory
    _, prior2, solved2 = run.stages[1].trajectory
    count = 0
    original = restoration.proximal

    def omit_first(proposal, *args, **kwargs):
        nonlocal count
        count += 1
        return proposal if count == 1 else original(proposal, *args, **kwargs)

    with patch.object(restoration, "proximal", side_effect=omit_first):
        rerun = model._restore(raw)
    if count != 2:
        raise RuntimeError("A one-stage intervention must traverse both solver stages")
    return (raw, apply(run.coarse), apply(prior1), apply(solved1), apply(prior2), run.restored,
            rerun.restored, apply(torch.lerp(prior2, solved2, .5)))


def prediction_metadata(rt):
    plan = diagnostic(rt["run_id"])
    return dict(status="PREDICTIONS_FROZEN", count=600, code_commit=rt["code_commit"], parent=plan.parent,
                cases=list(protocol.original.VIEWS), models=list(plan.arms), modes=list(plan.modes),
                source_truth_reads=0, target_reads=0)


@torch.no_grad()
def predict(runtime, side):
    rt, project, root, parent_rt, parent_root, cfg = spec(runtime)
    shared.prior.base.numerical_policy()
    protocol.verify_weights(parent_root, side, parent_rt, cfg)
    plan = diagnostic(rt["run_id"])
    source, source_ids, _ = shared.source_access(rt, project, side)
    ids, rx, day, old, _, controls = protocol.frozen(parent_rt, project, parent_root, cfg, side)
    all_ids, *_ = shared.prior.previous.combined_controls(project, side)
    selected = np.flatnonzero(np.isin(all_ids, ids))
    if not np.array_equal(all_ids[selected], ids):
        raise ValueError("Parent source-V physical rows differ")
    contract = shared.overlap.v_contract(rt, side, all_ids)
    cache = project / "runs" / shared.overlap.RUN / side / "source-v-branches"
    indices = tensor(selected.astype(np.int64, copy=False), "cpu")
    reader = shared.route.joint.source_teacher(rt, side, differentiable=False)
    models = {name: load_observation_restorer(parent_root / side / name / "model.pt", "cuda")
              for name in plan.arms}
    readouts = attribution_waves if rt["run_id"] == ATTRIBUTION_RUN else observation_waves

    def classify(wave):
        logits = reader(wave)
        if (not bool(wave.isfinite().all()) or not bool(logits.isfinite().all()) or
                logits.shape != (len(wave), shared.prior.lag.parent.gain.validation.CLASSES_PER_SIDE[side])):
            raise FloatingPointError("Invalid no-query restored IQ or frozen reader output")
        return logits.argmax(-1)

    if rt["run_id"] == ATTRIBUTION_RUN:
        sample = shared.source_iq_tensor(protocol.original.packets(source, source_ids[:2], side), "cuda")
        for model in models.values():
            for wave in readouts(model, sample):
                classify(wave)
        print("REAL_CHECKPOINT_NO_QUERY_SMOKE_PASS", side, flush=True)

    decisions = []
    for scene_index, scene in enumerate(protocol.original.VIEWS):
        frame = shared.overlap.load_scene(cache / f"{scene}.pt", contract, scene, "cpu")
        observed = frame.received[indices].to("cuda")
        batches = []
        for raw in observed.split(shared.prior.stage.BATCH[side]):
            labels = [classify(wave) for model in models.values() for wave in readouts(model, raw)]
            labels = torch.stack(labels).reshape(len(plan.arms), len(plan.modes), len(raw))
            batches.append(np.asarray(labels.cpu().tolist(), dtype=np.int16))
        values = np.concatenate(batches, axis=-1)
        if not np.array_equal(values[:, plan.modes.index("final")],
                              old[scene_index, :, protocol.READOUTS.index("final")]):
            raise ValueError("Frozen original decisions differ from the parent source panel")
        if rt["run_id"] == ATTRIBUTION_RUN:
            raw = controls[scene_index, protocol.original.CONTROLS.index("raw")]
            if any(not np.array_equal(current, raw) for current in values[:, plan.modes.index("raw")]):
                raise ValueError("Frozen raw-control decisions differ from the parent source panel")
        decisions.append(values)
        print("SOLVER_COORDINATE_PREDICTED", side, scene, len(ids), flush=True)
    folder = root / side
    with (folder / "predictions.npz").open("xb") as stream:
        np.savez(stream, ids=ids, rx=rx, day=day, decisions=np.stack(decisions))
    write(folder / "prediction.json", prediction_metadata(rt))


def frozen(rt, root, side):
    proof = read(root / side / "prediction.json")
    expected = prediction_metadata(rt)
    if any(proof.get(k) != v for k, v in expected.items()):
        raise ValueError("Incomplete same-weight prediction frame")
    with np.load(root / side / "predictions.npz", allow_pickle=False) as saved:
        ids, rx, day, decisions = (saved[k] for k in ("ids", "rx", "day", "decisions"))
    if decisions.shape != (len(expected["cases"]), len(expected["models"]), len(expected["modes"]), expected["count"]):
        raise ValueError("Unexpected prediction shape")
    return ids, rx, day, decisions


def attribution_scores(truth, decisions, rx, draws):
    hit = dict(zip(ATTRIBUTION_MODES, np.moveaxis(decisions == truth, 1, 0), strict=True))
    pairs = dict(zip(TRANSITIONS, zip(TRAJECTORY[1:], TRAJECTORY[:-1], strict=True), strict=True))
    pairs.update(first_solve_off=("first_solve_off", "final"), second_half_step=("second_half_step", "final"),
                 final_vs_raw=("final", "raw"))
    results = {}
    for scene, selection in [(label, slice(i, i + 1)) for i, label in enumerate(protocol.original.VIEWS)] + [
            ("hard", slice(1, 3))]:
        rows = {}
        for name, (later, earlier) in pairs.items():
            after, before = hit[later][selection], hit[earlier][selection]
            delta = (after.astype(np.int8) - before).mean(axis=0)
            rows[name] = dict(**shared.count_delta(after.ravel(), before.ravel()),
                              ci95_pp=np.quantile(delta[draws].mean(1) * 100, [.025, .975]).tolist())
        remaining = hit["raw"][selection] & ~hit["final"][selection]
        first = {}
        for name, mode in zip(TRANSITIONS, TRAJECTORY[1:], strict=True):
            lost_here = remaining & ~hit[mode][selection]
            first[name] = int(lost_here.sum())
            remaining = remaining & ~lost_here
        results[scene] = dict(counts={key: int(value[selection].sum()) for key, value in hit.items()},
                              contrasts=rows, first_loss_for_raw_correct_final_wrong=first,
                              rx={str(label): {"n": int((rx == label).sum()) * len(hit["final"][selection]),
                                              **{key: int(value[selection][:, rx == label].sum())
                                                 for key, value in hit.items()}}
                                  for label in np.unique(rx)})
    return results


def score(runtime):
    from .unified_inherited_v_truth import source_truth

    rt, project, root, parent_rt, parent_root, cfg = spec(runtime)
    plan = diagnostic(rt["run_id"])
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or read(root / "state.json")["status"] != "PREDICTIONS_FROZEN":
        raise ValueError("Truth-side scoring must follow both frozen source predictions")
    matrices = {side: frozen(rt, root, side) for side in shared.WIDTH}
    for side, (ids, rx, day, decisions) in matrices.items():
        if rt["run_id"] == ATTRIBUTION_RUN:
            expected = protocol.frozen(parent_rt, project, parent_root, cfg, side)
            if any(not np.array_equal(a, b) for a, b in zip((ids, rx, day), expected[:3], strict=True)):
                raise ValueError("Stage diagnostic physical IDs differ from parent")
        truth = source_truth(project, side, ids, rx)
        rng = np.random.default_rng(2026120315)
        cells = [np.flatnonzero(rx == x) for x in np.unique(rx)]
        draws = np.concatenate([rng.choice(cell, (1500, len(cell))) for cell in cells], axis=1)
        result = {}
        for index, name in enumerate(plan.arms):
            if rt["run_id"] == ATTRIBUTION_RUN:
                result[name] = attribution_scores(truth, decisions[:, index], rx, draws)
                continue
            rows = {}
            for comparison, later, earlier in (("stage1_solve", 2, 1), ("stage2_solve", 0, 3),
                                                ("final_vs_stage1_prior", 0, 1)):
                before = decisions[:, index, earlier] == truth
                after = decisions[:, index, later] == truth
                cases = {}
                for scene, selection in [(label, slice(i, i + 1)) for i, label in enumerate(protocol.original.VIEWS)] + [("hard", slice(1, 3))]:
                    a, b = after[selection], before[selection]
                    delta = (a.astype(np.int8) - b.astype(np.int8)).mean(axis=0)
                    cases[scene] = dict(**shared.count_delta(a.reshape(-1), b.reshape(-1)),
                                        ci95_pp=np.quantile(delta[draws].mean(1) * 100, [.025, .975]).tolist())
                rows[comparison] = cases
            result[name] = rows
        write(root / side / "source-scores.json", dict(status="SOURCE_SCORED", truth_last=True,
                                                        target_reads=0, results=result))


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
    run = ctx.get("run_id", RUN)
    diagnostic(run)
    rt.update(run_id=run, code_commit=release_commit(repo), runner=MODULE,
              run_root=str(project / "runs" / run), release_root=str(project / "releases" / f"{run}-release"))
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
