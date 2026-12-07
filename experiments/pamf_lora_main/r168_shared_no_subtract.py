"""Replay raw received IQ with the exact R168 action and no subtraction."""

import argparse
import os
from pathlib import Path

import numpy as np
import torch

from .r168_shared_factorial import MODES, SEED, dispatch
from .r168_shared_source_run import (
    BATCH, SIDES, VIEWS, bind_simulator, classify, evaluation_case, identity_action, iq, panel, read, replay,
    scoring_reader, shared, write,
)
from .r168_shared_trainable import solve
from .simulator_joint_restorer import SimulatorAction


REFERENCE = "20261207-diagnostic-r168-factorial-lora-wisig-s2026120733-r01"
PREVIOUS = {"raw": "raw", "exact_subtract": "exact_both",
            "learned_subtract": "exact_action_learned_subtract"}


def frozen_comparison(project, side):
    prior = project / "runs" / REFERENCE
    if read(prior / "state.json") != dict(status="SOURCE_SCORED", truth_last=True, target_reads=0):
        raise ValueError("Frozen factorial reference must be complete")
    ids, rx, day = panel(project, side)
    with np.load(prior / f"{side}.npz", allow_pickle=False) as data:
        if not all(np.array_equal(left, data[key])
                   for left, key in zip((ids, rx, day), ("ids", "rx", "day"), strict=True)):
            raise ValueError("Frozen comparison physical packets differ")
        decisions = data["decisions"]
    if decisions.shape != (len(VIEWS), len(MODES), len(ids)):
        raise ValueError("Frozen comparison matrix incomplete")
    return ids, rx, day, {label: decisions[:, MODES.index(name)] for label, name in PREVIOUS.items()}


def exact_action_raw(raw, action):
    return solve(raw, action, raw.real.new_zeros((len(raw), 1)))


@torch.no_grad()
def predict(rt, side):
    bind_simulator(rt)
    project, root = Path(rt["project"]), Path(rt["run_root"])
    source, uids, _ = shared.source_access(rt, project, side)
    reader = scoring_reader(rt, side)
    sample = iq(replay.protocol.original.packets(source, uids[:2], side))
    identity = SimulatorAction.pack([identity_action(sample.shape[-1])] * len(sample), sample.device)
    output = exact_action_raw(sample, identity)
    torch.testing.assert_close(sample, output, rtol=2e-6, atol=2e-7)
    classify(reader, output, side)
    print("REAL_FROZEN_NO_QUERY_SMOKE_PASS", side, flush=True)

    ids, rx, day, previous = frozen_comparison(project, side)
    clean, render = replay.replay_inputs(project, side, ids, rx, day, with_action=True)
    rows = []
    for k, scene in enumerate(VIEWS):
        labels, raw_labels = [], []
        for start in range(0, len(ids), BATCH):
            part = range(start, min(start+BATCH, len(ids)))
            cases = [evaluation_case(clean[i], scene, lambda i=i: render(i, scene), side) for i in part]
            raw = iq(np.stack([case[1] for case in cases]))
            action = SimulatorAction.pack([case[3] for case in cases], raw.device)
            restored = exact_action_raw(raw, action)
            if not restored.isfinite().all():
                raise FloatingPointError(f"Invalid no-subtraction restore at {side}/{scene}")
            if scene == "clean":
                torch.testing.assert_close(raw, restored, rtol=2e-6, atol=2e-7)
            raw_labels.append(classify(reader, raw, side))
            labels.append(classify(reader, restored, side))
        if not np.array_equal(np.concatenate(raw_labels), previous["raw"][k]):
            raise ValueError(f"Raw reference changed at {side}/{scene}")
        rows.append(np.concatenate(labels))
        print("RAW_EXACT_ACTION_FROZEN", side, scene, len(ids), flush=True)
    with (root / f"{side}.npz").open("xb") as out:
        np.savez(out, decisions=rows, ids=ids, rx=rx, day=day)


def matched_scores(predictions, truth, draws):
    hits = {name: guessed == truth for name, guessed in predictions.items()}
    candidate = hits["no_subtract"]
    paired = {}
    for name in PREVIOUS:
        change = candidate.astype(np.int8) - hits[name]
        paired[name] = dict(net=int(change.sum()), fixed=int((change > 0).sum()), harmed=int((change < 0).sum()),
                            ci95_pp=np.quantile(change.mean(0)[draws].mean(-1)*100, [.025, .975]).tolist())
    return dict(count=int(candidate.size), correct={name: int(matrix.sum()) for name,matrix in hits.items()},
                paired=paired)


def score(rt):
    from .unified_inherited_v_truth import source_truth

    root, project = Path(rt["run_root"]), Path(rt["project"])
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or read(root / "state.json")["status"] != "PREDICTIONS_FROZEN":
        raise ValueError("Both predictions must be frozen before CPU source truth scoring")
    frozen = {}
    for side in SIDES:
        ids, rx, day, previous = frozen_comparison(project, side)
        with np.load(root / f"{side}.npz", allow_pickle=False) as data:
            if not all(np.array_equal(left, data[key])
                       for left,key in zip((ids, rx, day), ("ids","rx","day"), strict=True)):
                raise ValueError("No-subtraction predictions use different physical packets")
            candidate = data["decisions"]
        if candidate.dtype.kind not in "iu" or candidate.shape != previous["raw"].shape:
            raise ValueError("No-subtraction decisions incomplete")
        frozen[side] = ids, rx, day, dict(**previous, no_subtract=candidate)
    rng = np.random.default_rng(SEED + 1)
    result = {}
    for side, (ids, rx, day, all_views) in frozen.items():
        truth = source_truth(project, side, ids, rx)
        groups = [np.flatnonzero(rx == key) for key in np.unique(rx)]
        draws = np.concatenate([rng.choice(group, (2000, len(group))) for group in groups], axis=1)
        result[side] = dict(
            scene={scene: matched_scores({name: data[k:k+1] for name,data in all_views.items()}, truth, draws)
                   for k,scene in enumerate(VIEWS)},
            six=matched_scores({name: data[1:] for name,data in all_views.items()}, truth, draws),
        )
    write(root / "scores.json", dict(status="SOURCE_SCORED", truth_last=True, target_reads=0, results=result))
    print("CPU_TRUTH_LAST_NO_SUBTRACTION_COMPLETE", len(SIDES), len(VIEWS), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("dispatch", "predict", "score"))
    parser.add_argument("runtime", type=Path)
    parser.add_argument("side", nargs="?", choices=SIDES)
    args = parser.parse_args()
    rt = read(args.runtime)
    if args.stage == "dispatch":
        dispatch(args.runtime, rt)
    elif args.stage == "predict":
        predict(rt, args.side)
    else:
        score(rt)


if __name__ == "__main__":
    main()
