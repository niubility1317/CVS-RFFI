"""Freeze preselected checkpoint trajectories and score only the recorded source-V panel."""

import os

import numpy as np
import torch

from experiments.cric_dura_comparison.io import read, tensor, write

from . import shared_receive_waveform_run as registered
from .observation_gain_train import simulate_packet
from .receive_waveform_branch_train import GROUPS, SNAPSHOTS, forward_readouts
from .shared_iq_restorer import power
from .shared_receive_waveform import SharedReceiveWaveform


VIEWS = registered.VIEWS
CONTROLS = registered.CONTROLS
STAGES = ("q", "signal", "p1", "x1", "p2", "x2")
CHECKPOINTS = (
    *(("pretrain", step) for step in SNAPSHOTS if step <= 320),
    *((group, step) for group in GROUPS for step in SNAPSHOTS if step > 320),
)
WAVE_METRICS = ("nmse", "edit_rms_ratio")
RAW_WAVE_REFS = ("signal_nmse", "canonical_nmse")
SUMMARY_QUANTILES = (.1, .5, .9)
V_PACKETS = 600
U_PACKETS = 60


def _key(group, step):
    return f"{group}/{step:04d}"


def _class_count(side):
    return registered.shared.prior.lag.parent.gain.validation.CLASSES_PER_SIDE[side]


def _metadata(rt, side):
    return dict(status="PREDICTIONS_FROZEN", code_commit=rt["code_commit"], side=side,
                views=list(VIEWS), controls=list(CONTROLS), stages=list(STAGES),
                checkpoints=[_key(*row) for row in CHECKPOINTS],
                v_packets=V_PACKETS, held_u_packets=U_PACKETS, source_truth_reads=0,
                target_reads=0, held_u_simulator_split="branch-held-u",
                held_u_aperture="compensated", held_u_draw=0,
                held_u_wave_metrics=list(WAVE_METRICS),
                held_u_raw_metrics=list(RAW_WAVE_REFS),
                held_u_wave_references={"q": "s", "signal": "s", "p1": "x", "x1": "x", "p2": "x", "x2": "x"})


def _source_frames(rt, project, side, ids):
    shared = registered.shared
    all_ids, *_ = shared.prior.previous.combined_controls(project, side)
    rows = np.flatnonzero(np.isin(all_ids, ids))
    if not np.array_equal(all_ids[rows], ids):
        raise ValueError("Source V ordering differs from the frozen prediction input")
    indices = tensor(rows.astype(np.int64, copy=False))
    contract = shared.overlap.v_contract(rt, side, all_ids)
    cache = project / "runs" / shared.overlap.RUN / side / "source-v-branches"
    return tuple(shared.overlap.load_scene(cache / f"{scene}.pt", contract, scene, "cpu")
                 .received.index_select(0, indices) for scene in VIEWS)


def _held_source_frames(rt, project, side):
    shared = registered.shared
    source, legal_ids, legal_rx = shared.source_access(rt, project, side)
    parent, proof, _ = registered.pairs(project, side)
    with np.load(parent / "source-selection.npz", allow_pickle=False) as selection:
        ids, rx, train_ids = (selection[key] for key in ("oracle_ids", "oracle_rx", "fit_ids"))
    legal = dict(zip(legal_ids.tolist(), legal_rx.tolist(), strict=True))
    if (len(ids) != U_PACKETS or ids.shape != rx.shape or len(np.unique(ids)) != len(ids)
            or np.intersect1d(ids, train_ids).size or len(np.unique(rx)) != 5
            or any(legal.get(key) != value for key, value in zip(ids.tolist(), rx.tolist(), strict=True))):
        raise ValueError("Expected physically disjoint, label-free source U holdout from the registered split")
    originals = registered.protocol.original.packets(source, ids, side)
    clean = shared.source_iq_tensor(np.asarray(originals, dtype=np.complex64))
    frames = [(clean, clean, clean)]
    for scene in VIEWS[1:]:
        draws = (simulate_packet(raw, key, receiver, scene, False, *shared.NATIVE_RF_HZ[side],
                                 proof["sampling"], split="branch-held-u")
                 for raw, key, receiver in zip(originals, ids, rx, strict=True))
        columns = [(observed[0], signal, canonical) for canonical, _, observed, signal, _ in draws]
        frames.append(tuple(shared.source_iq_tensor(np.asarray(waves, dtype=np.complex64))
                            for waves in zip(*columns, strict=True)))
    return ids, rx, tuple(frames)


def _classify(reader, wave, n_classes):
    logits = reader(wave)
    if logits.shape != (len(wave), n_classes) or not logits.isfinite().all():
        raise FloatingPointError("Invalid frozen source recognizer output")
    return np.asarray(logits.argmax(-1).tolist(), dtype=np.uint8)


def _trajectory_decisions(reader, waves, n_classes):
    stage_waves = torch.stack(tuple(waves[stage] for stage in STAGES))
    if not stage_waves.isfinite().all():
        raise FloatingPointError("Nonfinite reconstruction checkpoint readout")
    # Preserve the recognizer's historical packet batch size for each stage.
    parts = stage_waves.flatten(0, 1).split(stage_waves.shape[1])
    return np.stack([_classify(reader, part, n_classes) for part in parts])


def wave_metrics(raw, waves, signal, canonical):
    """Measure the frontend in receive space and the inversion in ground IQ space."""
    metrics = []
    for index, stage in enumerate(STAGES):
        wave = waves[stage]
        ref = signal if index < 2 else canonical
        nmse = power(wave - ref) / power(ref).clamp_min(1e-10)
        edit = (power(wave - raw) / power(raw).clamp_min(1e-10)).sqrt()
        metrics.append(torch.cat((nmse, edit), dim=-1))
    return torch.stack(metrics)


@torch.no_grad()
def predict(rt, project, root, side):
    shared = registered.shared
    shared.prior.base.numerical_policy()
    folder = root / side
    model = SharedReceiveWaveform("one_way").cuda().eval()
    # The historical recognizer resolves its modules from the side's source path.
    held_ids, held_rx, held = _held_source_frames(rt, project, side)
    reader = shared.route.joint.source_teacher(rt, side, differentiable=False)
    classes = _class_count(side)

    ids, rx, day, controls, _ = registered.source_panel(project, side)
    v_frames = _source_frames(rt, project, side, ids)
    batch = registered.PREDICTION_BATCH[side]

    def raw_prediction(raw):
        return np.concatenate([_classify(reader, block.cuda(), classes) for block in raw.split(batch)])

    for j, frame in enumerate(v_frames):
        if not np.array_equal(raw_prediction(frame), controls[j, CONTROLS.index("raw")]):
            raise ValueError("Replayed raw decisions differ from the original default head")
    held_raw = np.stack([raw_prediction(frame[0]) for frame in held])
    held_raw_metrics = np.asarray([
        torch.cat(tuple(power(raw - ref) / power(ref).clamp_min(1e-10)
                        for ref in (signal, canonical)), dim=-1).tolist()
        for raw, signal, canonical in held
    ], dtype=np.float32)
    v_predictions, u_predictions, u_metrics = [], [], []
    for group, step in CHECKPOINTS:
        path = folder / group / f"step-{step:04d}.pt"
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        if step == 0:
            original = held[0][0][:2].cuda()
            initial = forward_readouts(model, original, group)
            for stage in STAGES:
                torch.testing.assert_close(initial[stage], original, atol=2e-6, rtol=2e-6)
        v_stages, u_stages, u_errors = [], [], []
        for raw_v, (raw_u, signal, canonical) in zip(v_frames, held, strict=True):
            v_blocks = [_trajectory_decisions(reader, forward_readouts(model, raw.cuda(), group), classes)
                        for raw in raw_v.split(batch)]
            v_stages.append(np.concatenate(v_blocks, axis=-1))
            u_blocks, error_blocks = [], []
            for y, s, x in zip(raw_u.split(batch), signal.split(batch), canonical.split(batch), strict=True):
                y, s, x = (value.cuda() for value in (y, s, x))
                stages = forward_readouts(model, y, group)
                u_blocks.append(_trajectory_decisions(reader, stages, classes))
                error_blocks.append(np.asarray(wave_metrics(y, stages, s, x).tolist(), dtype=np.float32))
            u_stages.append(np.concatenate(u_blocks, axis=-1))
            u_errors.append(np.concatenate(error_blocks, axis=1))
        v_predictions.append(np.stack(v_stages))
        u_predictions.append(np.stack(u_stages))
        u_metrics.append(np.stack(u_errors))
        print("BRANCH_CHECKPOINT_PREDICTED", side, group, step, len(ids), len(held_ids), flush=True)
    with (folder / "branch-predictions.npz").open("xb") as stream:
        np.savez_compressed(stream, ids=ids, rx=rx, day=day, controls=controls,
                            decisions=np.stack(v_predictions),
                            held_ids=held_ids, held_rx=held_rx, held_raw=held_raw, held_raw_metrics=held_raw_metrics,
                            held_decisions=np.stack(u_predictions), held_metrics=np.stack(u_metrics))
    write(folder / "branch-prediction.json", _metadata(rt, side))


def frozen(rt, root, side):
    folder = root / side
    proof = read(folder / "branch-prediction.json")
    if proof != _metadata(rt, side):
        raise ValueError("Missing frozen source branch checkpoint matrix or invalid provenance")
    with np.load(folder / "branch-predictions.npz", allow_pickle=False) as file:
        data = {key: file[key] for key in file.files}
    shapes = {
        "ids": (V_PACKETS,), "rx": (V_PACKETS,), "day": (V_PACKETS,),
        "controls": (len(VIEWS), len(CONTROLS), V_PACKETS),
        "decisions": (len(CHECKPOINTS), len(VIEWS), len(STAGES), V_PACKETS),
        "held_ids": (U_PACKETS,), "held_rx": (U_PACKETS,), "held_raw": (len(VIEWS), U_PACKETS),
        "held_raw_metrics": (len(VIEWS), U_PACKETS, len(RAW_WAVE_REFS)),
        "held_decisions": (len(CHECKPOINTS), len(VIEWS), len(STAGES), U_PACKETS),
        "held_metrics": (len(CHECKPOINTS), len(VIEWS), len(STAGES), U_PACKETS, len(WAVE_METRICS)),
    }
    if set(data) != set(shapes) or any(data[key].shape != shape for key, shape in shapes.items()):
        raise ValueError("Frozen source branch prediction coverage is incomplete")
    for key in ("controls", "decisions", "held_raw", "held_decisions"):
        array = data[key]
        if array.dtype.kind not in "iu" or array.min() < 0 or array.max() >= _class_count(side):
            raise ValueError(f"Invalid frozen category indices in {key}")
    if any(not np.isfinite(data[key]).all() or np.any(data[key] < 0)
           for key in ("held_metrics", "held_raw_metrics")):
        raise ValueError("Invalid held-U waveform measurements")
    return data


def _hist(decisions, classes):
    return np.bincount(decisions, minlength=classes).tolist()


def _held_summary(data, classes):
    summary = {}
    for i, (group, step) in enumerate(CHECKPOINTS):
        views = {}
        for j, scene in enumerate(VIEWS):
            raw = data["held_raw"][j]
            prior = raw
            stages = {}
            for k, stage in enumerate(STAGES):
                current = data["held_decisions"][i, j, k]
                metrics = data["held_metrics"][i, j, k]
                stages[stage] = dict(
                    quantiles=dict(zip(WAVE_METRICS, np.quantile(metrics, SUMMARY_QUANTILES, axis=0)
                                       .transpose().tolist(), strict=True)),
                    class_histogram=_hist(current, classes),
                    disagreed_with_raw=int(np.count_nonzero(current != raw)),
                    disagreed_with_preceding_stage=int(np.count_nonzero(current != prior)),
                )
                prior = current
            views[scene] = dict(raw_class_histogram=_hist(raw, classes), stages=stages)
        summary[_key(group, step)] = views
    raw_waveform = {
        scene: dict(zip(RAW_WAVE_REFS, np.quantile(data["held_raw_metrics"][j], SUMMARY_QUANTILES, axis=0)
                        .transpose().tolist(), strict=True)) for j, scene in enumerate(VIEWS)
    }
    return dict(packets=U_PACKETS, labels_used=0, metric_quantiles=list(SUMMARY_QUANTILES),
                raw_waveform=raw_waveform, checkpoints=summary)


def _candidate_stage(group):
    return "signal" if group == "front" else "x2"


def score_matrix(truth, data, policy, classes):
    draws = registered.bootstrap(data["rx"], policy)
    failures = {group: [] for group in GROUPS}
    by_view, candidates, raw_rows, strong_rows = {}, {group: [] for group in GROUPS}, [], []
    final_indices = {group: CHECKPOINTS.index((group, max(SNAPSHOTS))) for group in GROUPS}
    for j, scene in enumerate(VIEWS):
        control_hits = data["controls"][j] == truth
        raw, strong = control_hits[0], control_hits[np.argmax(control_hits.sum(axis=1))]
        raw_rows.append(raw)
        strong_rows.append(strong)
        checkpoints, finals = {}, {}
        for i, (group, step) in enumerate(CHECKPOINTS):
            packet_predictions = data["decisions"][i, j]
            preceding = raw
            stages = {}
            for stage, prediction in zip(STAGES, packet_predictions, strict=True):
                hits = prediction == truth
                stages[stage] = dict(correct=int(hits.sum()), class_histogram=_hist(prediction, classes),
                                     against_raw=registered.shared.count_delta(hits, raw),
                                     against_preceding_stage=registered.shared.count_delta(hits, preceding))
                preceding = hits
            checkpoints[_key(group, step)] = stages
            if i not in final_indices.values():
                continue
            candidate_stage = _candidate_stage(group)
            final = packet_predictions[STAGES.index(candidate_stage)] == truth
            candidates[group].append(final)
            tolerance = policy["clean_noninferiority_pp"] if j == 0 else policy["low_view_noninferiority_pp"]
            against_strong = registered.paired(final, strong, draws)
            if against_strong["delta_pp"] < -tolerance:
                failures[group].append(f"{scene}/noninferiority")
            groups = {}
            for field, labels in (("rx", data["rx"]), ("tx", truth), ("day", data["day"])):
                cells = {}
                for label in np.unique(labels):
                    keep = labels == label
                    stat = registered.shared.count_delta(final[keep], strong[keep])
                    cells[str(label)] = dict(packets=int(keep.sum()), **stat)
                    if (field != "day" and keep.sum() >= policy["subgroup_min_packets"]
                            and stat["delta_pp"] < -policy["subgroup_max_drop_pp"]):
                        failures[group].append(f"{scene}/{field}/{label}")
                groups[field] = cells
            finals[group] = dict(stage=candidate_stage, correct=int(final.sum()), against_strong=against_strong,
                                 against_raw=registered.paired(final, raw, draws),
                                 against_signal=registered.paired(final, packet_predictions[1] == truth, draws),
                                 groups=groups)
        comparisons = {}
        for candidate, control in (("joint", "frozen"), ("legacy", "joint"), ("spectral", "joint"),
                                   ("spectral", "legacy")):
            a, b = [data["decisions"][final_indices[group], j] == truth for group in (candidate, control)]
            comparisons[f"{candidate}_vs_{control}"] = {
                stage: registered.paired(a[STAGES.index(stage)], b[STAGES.index(stage)], draws)
                for stage in ("q", "signal", "x2")
            }
        by_view[scene] = dict(strongest=CONTROLS[int(np.argmax(control_hits.sum(axis=1)))],
                              controls=dict(zip(CONTROLS, control_hits.sum(axis=1).tolist(), strict=True)),
                              raw_class_histogram=_hist(data["controls"][j, 0], classes),
                              checkpoints=checkpoints, finals=finals, matched_comparisons=comparisons)
    difficult_raw, difficult_strong = np.stack(raw_rows[1:]), np.stack(strong_rows[1:])
    difficult_comparisons = {}
    for group, rows in candidates.items():
        difficult_final = np.stack(rows[1:])
        comparison = registered.paired(difficult_final, difficult_raw, draws)
        difficult_comparisons[group] = comparison
        if comparison["ci95_pp"][0] <= 0:
            failures[group].append("low_scenes/no_confirmed_gain_vs_raw")
        if np.sum(difficult_raw & ~difficult_final) > np.sum(difficult_raw & ~difficult_strong):
            failures[group].append("low_scenes/more_raw_correct_packets_lost")
    return dict(results=by_view, difficult_vs_raw=difficult_comparisons, failures=failures,
                passes={group: not issues for group, issues in failures.items()})


def score(rt, project, root):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or read(root / "state.json")["status"] != "PREDICTIONS_FROZEN":
        raise ValueError("Independent CPU scoring requires both branch prediction matrices to be frozen")
    matrices = {}
    for side in registered.shared.WIDTH:
        data = frozen(rt, root, side)
        ids, rx, day, controls, cfg = registered.source_panel(project, side)
        expected = dict(ids=ids, rx=rx, day=day, controls=controls)
        if any(not np.array_equal(data[key], value) for key, value in expected.items()):
            raise ValueError("Frozen matrix must match the preregistered source panel before reading truth")
        matrices[side] = data, cfg["source_screen"]

    from .unified_inherited_v_truth import source_truth

    passes = {}
    for side, (data, policy) in matrices.items():
        classes = _class_count(side)
        truth = source_truth(project, side, data["ids"], data["rx"])
        scored = score_matrix(truth, data, policy, classes)
        passed = scored["passes"]
        passes[side] = passed
        write(root / side / "branch-scores.json", dict(status="SOURCE_SCORED", code_commit=rt["code_commit"],
              truth_last=True, target_reads=0, source_v_packets=len(truth),
              heldout_source_u=_held_summary(data, classes), **scored))
        print("BRANCH_V_SCORED", side, passed, flush=True)
    return dict(passes=passes, advance=[group for group in GROUPS if all(p[group] for p in passes.values())])
