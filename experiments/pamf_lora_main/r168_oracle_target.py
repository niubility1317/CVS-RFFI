"""Target-benchmark simulator oracle diagnostic with independent truth-last scoring."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import os
from pathlib import Path
import subprocess
import sys
import zipfile

import numpy as np
import torch

from experiments.cric_dura_comparison.evaluation import handle, metrics, reject_truth
from experiments.pamf_repl_view_shuffle.dura_baseline import historical
from .data import CLASSES, TARGET, label_ids, packet_indices, physical_ids, recording
from .full_packet_views import native, target_contract
from .observation_gain_exact_source_v_probe import split_received
from .r168_shared_source_run import (
    SIDES, VIEWS, action_from_trace, bind_simulator, classify, identity_action, iq,
    read, replay, scoring_reader, shared, write,
)
from .r168_shared_trainable import solve
from .simulator_joint_restorer import SimulatorAction


SEED = 2026120761
F_SEED = 2026092701
MODES = ("raw", "subtract_only", "action_only", "r168")
WISIG_COUNTS = {"cross_rx": 126000, "cross_both": 42000}
LORA_PER_RX = 32
COUNTS = {"lora": LORA_PER_RX * len(TARGET), "wisig": sum(WISIG_COUNTS.values()) // 100}
BATCH = 8


def sample_positions(count, n, ordinal):
    return np.sort(np.random.default_rng([SEED, ordinal]).choice(count, n, replace=False))


def lora_panel(project):
    recordings = project / "releases/20261122-phase1-lora-full-aligned-data-r01-release/data/target"
    cache = project / "runs/20261207-phase1-r170-formal-lora-wisig-s2026120541-r174/lora-iq"
    count = target_contract(recordings)["per_receiver"]
    for ordinal, receiver in enumerate(TARGET):
        positions = sample_positions(count, LORA_PER_RX, ordinal)
        yield receiver, physical_ids(receiver, count)[positions], positions, native(recordings, receiver, count), cache / receiver


def wisig_panel(rt, project):
    reader_config = historical(rt, "predict", F_SEED)
    # Read only the class vocabulary from this TX-blind historical prediction configuration.
    classes = reader_config["classes"]
    full = project / "runs/20261123-phase1-wisig-r69-paired-main-m6-r01/full_views"
    registered = project / "runs/20261002-phase1-cvs-residual-sixscene-manysig-m8-r01/received_views"
    manifest = read(registered / "manifest.json")
    reject_truth(manifest)
    if (manifest["status"], manifest["channel"], manifest["count"], manifest["truth_read"]) != (
        "VALIDATED_ONCE", "residual/post_sync/noeq", sum(WISIG_COUNTS.values()), False
    ) or manifest["scenes"] != list(VIEWS[1:]):
        raise ValueError("Unexpected WiSig simulation reference")
    clean = np.load(manifest["clean_ref"], mmap_mode="r", allow_pickle=False)
    if clean.shape != (sum(WISIG_COUNTS.values()), 2, 256) or clean.dtype != np.float32:
        raise ValueError("Unexpected WiSig target recording geometry")
    for ordinal, (task, count) in enumerate(WISIG_COUNTS.items(), len(TARGET)):
        contract, ids, positions = handle(full / task, classes)
        reject_truth(contract)
        if (len(ids) != count or positions is None or int(positions.min()) < 0
                or int(positions.max()) >= len(clean) or contract["channel"] != "full/post_sync/noeq"
                or contract["observations_root"] != str(full) or contract["clean_ref"] != manifest["clean_ref"]
                or contract["latent_namespace"] != manifest["namespace"]
                or contract["receiver_session"] != manifest["session"]):
            raise ValueError("Unexpected WiSig Full contract")
        chosen = sample_positions(count, count // 100, ordinal)
        yield task, ids[chosen], positions[chosen], clean, full, manifest


def render_lora(packet, scene, receiver, position):
    from leo_practical.channel import ChannelStream, normalize_input, stable_seed
    from .packet_physics import CONTEXT, channel, hardware

    normalized, _ = normalize_input(packet)
    cfg = channel(scene)
    delay = cfg.fractional_delay_half_length
    seed = stable_seed(2026112207, "target", scene, receiver, str(int(position)))
    stream = ChannelStream(cfg, seed, hardware(scene, f"target/{receiver}"))
    received, meta, trace = stream.process(
        np.pad(normalized, (0, delay)), preceding_context=np.zeros(CONTEXT, dtype=normalized.dtype),
        return_traces=True, return_operator=True,
    )
    if (meta["boundary"] != "provided_context" or meta["channel_equalization_applied"]
            or meta["numerical_filter_latency_samples"] != delay):
        raise ValueError("Unexpected LoRa practical alignment")
    aperture = slice(delay, delay + len(packet))
    action, error = action_from_trace(normalized, aperture, 0, meta, trace)
    return received[aperture], split_received(received, meta, trace)[aperture], action, error


def render_wisig(iq_pair, ident, cfg, manifest):
    from leo_practical.channel import ChannelStream, normalize_input, receiver_for_session, stable_seed

    pair = iq_pair.astype(np.float64)
    normalized, _ = normalize_input(pair[0] + 1j * pair[1])
    seed = stable_seed(manifest["seed"], manifest["namespace"], cfg.scenario, str(ident))
    hardware = receiver_for_session(cfg, manifest["receiver_seed"], manifest["session"])
    stream = ChannelStream(cfg, seed, hardware)
    received, meta, trace = stream.process(normalized, return_traces=True, return_operator=True)
    signal = split_received(received, meta, trace)
    action, error = action_from_trace(normalized, slice(0, len(normalized)), stream.history_size, meta, trace)
    return received, signal, action, error


def pack_received(array):
    if array.ndim == 1:
        return array
    return array[0] + 1j * array[1]


def scene_predictions(reader, side, group, scene, pool):
    from leo_practical import Config

    key, ids, positions, clean, cache, *details = group
    observed = clean if scene == "clean" else np.load(cache / f"{scene}.npy", mmap_mode="r", allow_pickle=False)
    if observed.shape != clean.shape or observed.dtype != clean.dtype:
        raise ValueError(f"Unexpected stored received IQ shape or dtype at {side}/{scene}")
    if side == "wisig" and scene != "clean":
        manifest, = details
        config, = (item["config"] for item in manifest["evidence"] if item["scene"] == scene)
        cfg = replace(Config(**config), processing_route="full")
        if cfg.mode != "post_sync" or cfg.equalization_enabled or cfg.boundary != "reflect":
            raise ValueError("Unexpected WiSig Full processing configuration")

    def trace(i):
        position = positions[i]
        frozen = pack_received(observed[position])
        if side == "lora":
            received, signal, action, error = render_lora(clean[position], scene, key, position)
        else:
            received, signal, action, error = render_wisig(clean[position], ids[i], cfg, manifest)
        if not np.array_equal(received.astype(frozen.dtype, copy=False), frozen):
            difference = float(np.linalg.norm(received.astype(frozen.dtype) - frozen) /
                               max(np.linalg.norm(frozen), 1e-12))
            raise ValueError(f"Simulator IQ differs at {side}/{key}/{scene} slot {i}, relative L2 {difference:.6g}")
        return frozen, signal, action, error

    parts = []
    max_error = 0.
    for start in range(0, len(ids), BATCH):
        slots = range(start, min(start + BATCH, len(ids)))
        if scene == "clean":
            raw = iq(np.stack([pack_received(clean[positions[i]]) for i in slots]))
            labels = classify(reader, raw, side)
            parts.append(np.repeat(labels[None], len(MODES), axis=0))
            continue
        cases = list(pool.map(trace, slots))
        raw = iq(np.stack([case[0] for case in cases]))
        signal = iq(np.stack([case[1] for case in cases]))
        action = SimulatorAction.pack([case[2] for case in cases], raw.device)
        subtracted = raw - (raw - signal)
        zero = raw.real.new_zeros((len(raw), 1))
        waves = (raw, subtracted, solve(raw, action, zero), solve(subtracted, action, zero))
        if any(not wave.isfinite().all() for wave in waves):
            raise FloatingPointError(f"Nonfinite restoration at {side}/{scene}")
        parts.append(np.stack([classify(reader, wave, side) for wave in waves]))
        max_error = max(max_error, max(case[3] for case in cases))
    return np.concatenate(parts, axis=1), max_error


@torch.no_grad()
def smoke(rt, side):
    bind_simulator(rt)
    source, ids, _ = shared.source_access(rt, Path(rt["project"]), side)
    reader = scoring_reader(rt, side)
    raw = iq(replay.protocol.original.packets(source, ids[:2], side))
    action = SimulatorAction.pack([identity_action(raw.shape[-1])] * len(raw), raw.device)
    output = solve(raw, action, raw.real.new_zeros((len(raw), 1)))
    torch.testing.assert_close(output, raw, rtol=2e-6, atol=2e-7)
    classify(reader, output, side)
    print("REAL_FROZEN_NO_QUERY_SMOKE_PASS", side, raw.shape[-1], flush=True)


@torch.no_grad()
def predict(rt, side):
    bind_simulator(rt)
    project, root = Path(rt["project"]), Path(rt["run_root"])
    shared.source_access(rt, project, side)
    reader = scoring_reader(rt, side)
    groups = list(lora_panel(project) if side == "lora" else wisig_panel(rt, project))
    ids = np.concatenate([group[1] for group in groups])
    positions = np.concatenate([group[2] for group in groups])
    strata = np.concatenate([np.repeat(group[0], len(group[1])) for group in groups])
    if len(ids) != COUNTS[side] or len(set(ids.tolist())) != len(ids):
        raise ValueError("Registered target panel must have distinct physical records")
    rows, errors = [], {}
    with ThreadPoolExecutor(max_workers=rt["trace_workers"][side]) as pool:
        for scene in VIEWS:
            results = [scene_predictions(reader, side, group, scene, pool) for group in groups]
            rows.append(np.concatenate([item[0] for item in results], axis=1))
            errors[scene] = max(item[1] for item in results)
            print("VIEW_FROZEN", side, scene, len(ids), errors[scene], flush=True)
    with (root / f"{side}.npz").open("xb") as stream:
        np.savez(stream, ids=ids, positions=positions, strata=strata, decisions=rows)
    write(root / f"{side}-prediction.json", dict(
        run_id=rt["run_id"], side=side, commit=rt["code_commit"], views=list(VIEWS),
        modes=list(MODES), count=len(ids), exact_iq_matches=len(ids)*len(VIEWS[1:]),
        max_operator_relative_l2=errors, truth_read=False,
    ))


def frozen(root, side, classes):
    state = read(root / "predictions-frozen.json")
    if state["status"] != "ALL_PREDICTIONS_FROZEN" or state["counts"] != COUNTS:
        raise ValueError("Truth remains closed until both target panels are frozen")
    receipt = read(root / f"{side}-prediction.json")
    if (receipt["run_id"], receipt["commit"], receipt["side"], receipt["count"], receipt["truth_read"],
            receipt["exact_iq_matches"], receipt["views"], receipt["modes"]) != (
        state["run_id"], state["commit"], side, COUNTS[side], False, COUNTS[side]*len(VIEWS[1:]),
        list(VIEWS), list(MODES),
    ):
        raise ValueError("Frozen prediction receipt differs")
    with np.load(root / f"{side}.npz", allow_pickle=False) as data:
        ids, positions, strata, decisions = (data[key] for key in ("ids", "positions", "strata", "decisions"))
    if (ids.shape != positions.shape or ids.shape != strata.shape or ids.shape != (COUNTS[side],)
            or len(np.unique(ids)) != len(ids) or positions.dtype.kind not in "iu"
            or decisions.dtype.kind not in "iu" or decisions.shape != (len(VIEWS), len(MODES), len(ids))
            or decisions.min() < 0 or decisions.max() >= len(classes)
            or not np.all(decisions[0] == decisions[0, :1])):
        raise ValueError("Frozen prediction coverage, class range or Clean match differs")
    return state, ids, positions, strata, decisions


def report(root, side, state, classes, truth, decisions, dimensions):
    if truth.shape != (COUNTS[side],) or truth.min() < 0 or truth.max() >= len(classes):
        raise ValueError("Truth class map differs")
    masks = [("overall", "all", np.ones(len(truth), dtype=bool))]
    for dimension, values in dimensions.items():
        masks.extend((dimension, str(value), values == value) for value in np.unique(values))
    results = []
    for dimension, group, mask in masks:
        labels = truth[mask]
        for scene, predictions in zip(VIEWS, decisions, strict=True):
            raw_hit = predictions[0, mask] == labels
            for mode, guesses in zip(MODES, predictions[:, mask], strict=True):
                hit = guesses == labels
                repaired, damaged = int((hit & ~raw_hit).sum()), int((~hit & raw_hit).sum())
                row = metrics(labels, guesses, len(classes))
                row.pop("confusion")
                results.append(dict(dimension=dimension, group=group, view=scene, mode=mode, **row,
                                    correct=int(hit.sum()), repaired=repaired, damaged=damaged, net=repaired-damaged))
    write(root / f"{side}-scores.json", dict(
        run_id=state["run_id"], commit=state["commit"], side=side, truth_last=True,
        scores=results,
    ))
    print("TRUTH_LAST_SCORED", side, len(truth), flush=True)


def score_lora(root, archive_path):
    classes = list(CLASSES)
    state, ids, positions, strata, decisions = frozen(root, "lora", classes)
    bindings = []
    for ordinal, receiver in enumerate(TARGET):
        mask = strata == receiver
        chosen = sample_positions(2000, LORA_PER_RX, ordinal)
        if (not np.array_equal(positions[mask], chosen)
                or not np.array_equal(ids[mask], physical_ids(receiver, 2000)[chosen])):
            raise ValueError("LoRa score rows differ from preregistered physical positions")
        bindings.append((ordinal, receiver, mask, chosen))
    truth = np.empty(len(ids), dtype=np.int64)
    with zipfile.ZipFile(archive_path) as archive:
        for ordinal, receiver, mask, chosen in bindings:
            with recording(archive, f"{receiver}_test.h5", root) as capture:
                truth[mask] = label_ids(capture, 2000)[packet_indices(2000, ordinal)[chosen]]
    report(root, "lora", state, classes, truth, decisions,
           dict(receiver=strata, transmitter=np.asarray(classes)[truth]))


def score_wisig(rt):
    root, project = Path(rt["run_root"]), Path(rt["project"])
    cfg = historical(rt, "score", F_SEED)
    classes = cfg["classes"]
    state, ids, positions, strata, decisions = frozen(root, "wisig", classes)
    for task, expected_ids, expected_positions, *_ in wisig_panel(rt, project):
        mask = strata == task
        if not np.array_equal(ids[mask], expected_ids) or not np.array_equal(positions[mask], expected_positions):
            raise ValueError("WiSig score rows differ from preregistered physical positions")
    truth_rows = {}
    for task in WISIG_COUNTS:
        mapping = read(cfg["tests"][task]["truth"])
        truth_rows.update({str(ident): mapping[str(ident)] for ident in ids[strata == task]})
    rows = [truth_rows[str(ident)] for ident in ids]
    truth = np.asarray([row["label"] for row in rows], dtype=np.int64)
    report(root, "wisig", state, classes, truth, decisions, dict(
        split=strata, receiver=np.asarray([str(row["receiver"]) for row in rows]),
        date=np.asarray([str(row["day"]) for row in rows]), transmitter=truth,
    ))


def dispatch(runtime, rt):
    root = Path(rt["run_root"])
    root.mkdir(exist_ok=False)
    module = "experiments.pamf_lora_main.r168_oracle_target"

    def run_stage(stage, sides):
        jobs = []
        for side in sides:
            with (root / f"{side}-{stage}.log").open("x") as log:
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(rt["gpu"][side]) if stage != "score" else "",
                           OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="2")
                command = [sys.executable, "-u", "-m", module, stage, str(runtime), side]
                process = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT)
                jobs.append(process)
                print("WORKER_STARTED", stage, side, process.pid, env["CUDA_VISIBLE_DEVICES"], flush=True)
        codes = [process.wait() for process in jobs]
        if any(codes):
            raise RuntimeError(f"{stage} failed for one or more panels: {dict(zip(sides, codes, strict=True))}")

    run_stage("smoke", SIDES)
    run_stage("predict", SIDES)
    for side in SIDES:
        if not (root / f"{side}.npz").is_file() or not (root / f"{side}-prediction.json").is_file():
            raise ValueError("Missing frozen predictions")
    write(root / "predictions-frozen.json", dict(
        run_id=rt["run_id"], commit=rt["code_commit"], status="ALL_PREDICTIONS_FROZEN", counts=COUNTS,
    ))
    run_stage("score", ("wisig",))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("dispatch", "smoke", "predict", "score", "score-lora"))
    parser.add_argument("path", type=Path)
    parser.add_argument("side", nargs="?", choices=SIDES)
    parser.add_argument("--archive", type=Path)
    args = parser.parse_args()
    if args.stage == "score-lora":
        score_lora(args.path, args.archive)
        return
    rt = read(args.path)
    if args.stage == "dispatch":
        dispatch(args.path, rt)
    elif args.stage == "score" and args.side == "wisig":
        score_wisig(rt)
    elif args.stage in {"smoke", "predict"} and args.side:
        globals()[args.stage](rt, args.side)
    else:
        parser.error("A matching side is required")


if __name__ == "__main__":
    main()
