"""Source screen for shared restoration with controlled proposal gradients."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
import time

import numpy as np
import torch

from experiments.cric_dura_comparison.io import tensor
from experiments.pamf_lora_main import unified_practical_independent_dura_source as prior
from experiments.pamf_lora_main import unified_overlap_spectral_source as overlap
from experiments.pamf_lora_main.shared_iq_practical import practical_pairs
from experiments.pamf_lora_main.shared_iq_recognizer import TEACHER_ID, training_recognizer
from experiments.pamf_lora_main.shared_iq_restorer import (
    SharedIQRestorer, channels, load_restorer, power,
)
from experiments.pamf_lora_main.shared_iq_restorer_train import fit, partition


RUN = "20261203-phase1-shared-iq-coupled-source-s2026120312-r27"
SOURCE_PANEL = "20261203-phase1-shared-iq-coupled-source-s2026120312-r17"
PAIR_RUN = "20261203-phase1-shared-iq-coupled-source-s2026120312-r11"
EXPANDED_PAIR_RUN = "20261203-phase1-shared-iq-coupled-source-s2026120312-r25"
BASE_PER_RECEIVER = 256
REFERENCE_COMMIT = "6638889aaaf81fa9d92bc2e6d93124004ee252d6"
MODULE = "experiments.pamf_lora_main.shared_iq_restorer_source"
RECIPE = Path(__file__).with_name("shared_iq_restorer_recipe.json")
ARMS = ("coupled",)
GPUS = {"lora": (7,), "wisig": (2,)}
WIDTH = {"lora": 8192, "wisig": 256}
NATIVE_RF_HZ = {"lora": (1_000_000, 868_100_000), "wisig": (25_000_000, 2_462_000_000)}
MICRO = {"lora": 5, "wisig": 20}
MIN_FREE_MIB = {"lora": 4096, "wisig": 3072}
VIEWS = ("clean", "practical_low_suburban", "practical_low_urban")
CONTROLS = ("raw", "full", "other", "half_strength_merge")
READOUTS = (
    "reference", "coarse", "first", "second_proposal", "coupled",
    "gain_off", "physics_off", "time_off", "coarse_off", "timing_off", "phase_off", "budget_off",
    "timing_only", "reference_equal_edit", "phase_frame_off",
)
MODES = (*CONTROLS, *READOUTS)
TRANSPORT = ("proposal_rms", "after_cg_rms", "after_edit_cap_rms", "cg_signed_fraction", "deployed_signed_fraction")
read, write = prior.read, prior.write
window, route = prior.window, prior.route


def spec(runtime):
    rt = read(runtime)
    project, root = Path(rt["project"]), Path(rt["run_root"])
    if rt["run_id"] != RUN or root != project / "runs" / RUN:
        raise ValueError("Unexpected immutable source run root")
    cfg = read(RECIPE)
    if cfg.get("proposal_gradient_projection") and rt.get("source_pair_run") != EXPANDED_PAIR_RUN:
        raise ValueError("The matched proposal-gradient screen requires the frozen R25 source-U pairs")
    return rt, project, root, cfg


def source_access(rt, project, side):
    source, ids, _ = window.source_with_spawn_path(rt, side)
    ids = np.asarray(ids)
    receivers = prior.source_receivers(project, side, ids)
    expected = (0, 1, 2, 3, 4) if side == "lora" else (1, 3, 4, 6, 8)
    if tuple(np.unique(receivers)) != expected:
        raise ValueError("Source-U receivers differ from the registered split")
    return source, ids, receivers


def source_iq_tensor(values, device="cpu"):
    return tensor(np.ascontiguousarray(values).view(np.float32), device).view(torch.complex64)


# The frozen legacy Sinc reader consults parameter/buffer version counters.
def smoke(rt, side, model_cfg, packet):
    raw = source_iq_tensor(packet, "cuda")
    raw = raw / power(raw).clamp_min(1e-12).sqrt()
    model = SharedIQRestorer(model_cfg).cuda().eval()
    fit_reader = training_recognizer(rt, side)
    native = raw if side == "lora" else channels(raw)
    with torch.no_grad():
        restored = model(native)
        complex_output = model(raw)
        if restored.shape != native.shape or restored.dtype != native.dtype:
            raise ValueError("Native IQ representation changed")
        if float(power(complex_output - raw).max().sqrt()) > .02:
            raise ValueError("Fresh restoration is too far from identity")
        registered = route.joint.source_teacher(rt, side, differentiable=False)(complex_output)
    differentiable = complex_output.detach().requires_grad_(True)
    scores = fit_reader(differentiable)
    if scores.shape != (len(packet), prior.lag.parent.gain.validation.CLASSES_PER_SIDE[side]):
        raise ValueError("Frozen source reader shape mismatch")
    torch.testing.assert_close(scores.detach(), registered, rtol=1e-5, atol=1e-5)
    gradient, = torch.autograd.grad(scores[:, 0].sum(), differentiable)
    if not bool(gradient.isfinite().all() & (gradient.abs().amax() > 0)):
        raise FloatingPointError("The frozen default head has no finite source-IQ gradient")
    print("REAL_CHECKPOINT_NO_QUERY_SMOKE_PASS", side, flush=True)


def combine_receiver_pairs(base, extra, receivers):
    blocks = [value.unflatten(-2, (receivers, -1)) for value in (base, extra)]
    return torch.cat(blocks, dim=-2).flatten(-3, -2)


def prepare(runtime, side):
    rt, project, root, cfg = spec(runtime)
    source, ids, receivers = source_access(rt, project, side)
    sample = route.joint.source_io.packet_arrays(source, ids[:2], side)
    smoke(rt, side, cfg["model"], sample)
    sampling = cfg["sampling"]
    reuse = rt.get("source_pair_run")
    if reuse is not None:
        if reuse != EXPANDED_PAIR_RUN:
            raise ValueError("Expected the matching registered expanded source-U pair cache")
        cached = project / "runs" / reuse / side
        cert = read(cached / "prepare.json")
        counts = cert["receiver_counts"]
        if (cert["status"] != "SOURCE_PAIRS_READY" or cert["source_role"] != "U_s"
                or cert["reused_source_pairs"] != PAIR_RUN or cert["waveform_reference"] != "same_capture_origin"
                or counts != {str(rx): sampling["fit_per_receiver"] for rx in np.unique(receivers).tolist()}
                or any(cert[key] for key in ("source_tx_reads", "source_v_reads", "target_reads"))):
            raise ValueError("Expanded source pairs differ from the allowed same-origin source rows")
        write(root / side / "prepare.json", dict(cert, expanded_source_cache=reuse))
        print("EXPANDED_SOURCE_PAIRS_REUSED", side, reuse, flush=True)
        return
    base_rows, base_assignment = partition(ids, receivers, BASE_PER_RECEIVER, sampling["selection_seed"])
    cached = project / "runs" / PAIR_RUN / side
    cert = read(cached / "prepare.json")
    if (cert["status"] != "SOURCE_PAIRS_READY" or cert["source_role"] != "U_s"
            or cert["waveform_reference"] != "same_capture_origin"
            or any(cert[key] for key in ("source_tx_reads", "source_v_reads", "target_reads"))):
        raise ValueError("Expected the same-origin Practical source-U-only pair asset")
    with np.load(cached / "source-selection.npz", allow_pickle=False) as manifest:
        if (not np.array_equal(manifest["source_u_rows"], base_rows)
                or not np.array_equal(manifest["disturbance_tiers"], base_assignment)):
            raise ValueError("Source selection differs from the original same-origin comparison")
        base_origins = manifest["causal_capture"]
    remaining = ~np.isin(ids, base_rows.ravel())
    additional = sampling["fit_per_receiver"] - BASE_PER_RECEIVER
    extra_rows, extra_assignment = partition(ids[remaining], receivers[remaining], additional, sampling["selection_seed"])
    groups = len(base_rows)
    if extra_rows.shape != (groups, additional):
        raise ValueError("Expanded source sample must cover the original receiver groups")
    selected = np.concatenate((base_rows, extra_rows), axis=1)
    if len(np.unique(selected)) != selected.size:
        raise ValueError("Expanded supervision must add previously unused physical packets")
    physical_ids = extra_rows.ravel()
    raw = route.joint.source_io.packet_arrays(source, physical_ids, side)
    if raw.dtype != np.complex64 or raw.shape != (len(physical_ids), WIDTH[side]):
        raise ValueError("Source adapter changed native complex IQ")
    sample_hz, carrier_hz = NATIVE_RF_HZ[side]
    sessions = np.repeat(np.unique(receivers), additional)
    print("SOURCE_PAIR_EXPANSION_STARTED", side, len(physical_ids), flush=True)
    start = time.monotonic()
    observed, reference, extra_origins = practical_pairs(raw, physical_ids, sessions, extra_assignment,
                                                         sample_hz, carrier_hz, cfg["disturbance"], rt["release_root"])
    native = source_iq_tensor(raw)
    extra = dict(clean=native / power(native).clamp_min(1e-12).sqrt(), disturbed=source_iq_tensor(observed),
                 paired=source_iq_tensor(reference))
    base = torch.load(str(cached / "source-pairs.pt"), weights_only=True, mmap=True, map_location="cpu")
    if base["groups"] != groups:
        raise ValueError("Original source pairs must have the same receiver groups")
    combined = {key: combine_receiver_pairs(base[key], value, groups) for key, value in extra.items()}
    assignment = np.concatenate((base_assignment.reshape(2, groups, -1),
                                 extra_assignment.reshape(2, groups, -1)), axis=-1).reshape(2, -1)
    origins = np.concatenate((base_origins.reshape(2, groups, -1),
                              extra_origins.reshape(2, groups, -1)), axis=-1).reshape(2, -1)
    folder = root / side
    with (folder / "source-pairs.pt").open("xb") as stream:
        torch.save(dict(combined, groups=groups), stream)
    with (folder / "source-selection.npz").open("xb") as stream:
        np.savez(stream, source_u_rows=selected, disturbance_tiers=assignment, causal_capture=origins)
    write(folder / "prepare.json", dict(status="SOURCE_PAIRS_READY", source_role="U_s", source_tx_reads=0,
          source_v_reads=0, target_reads=0, reused_source_pairs=PAIR_RUN, waveform_reference="same_capture_origin",
          reused_physical=int(base_rows.size), additional_physical=int(extra_rows.size),
          simulation_seconds=time.monotonic()-start,
          receiver_counts={str(rx): sampling["fit_per_receiver"] for rx in np.unique(receivers).tolist()},
          disturbance_tier_counts=np.bincount(assignment.ravel(), minlength=6).tolist(),
          causal_by_scenario=np.bincount(assignment[origins], minlength=6).tolist(),
          aligned_by_scenario=np.bincount(assignment[~origins], minlength=6).tolist()))
    print("SOURCE_PAIRS_EXPANDED", side, selected.size, flush=True)


def fit_arm(runtime, side, arm):
    rt, project, root, cfg = spec(runtime)
    prior.base.numerical_policy()
    folder = root / side / arm
    prepared = read(root / side / "prepare.json")
    if (prepared["status"] != "SOURCE_PAIRS_READY" or prepared["reused_source_pairs"] != PAIR_RUN
            or prepared["waveform_reference"] != "same_capture_origin"):
        raise ValueError("Fit requires the registered same-origin source-only waveform pairs")
    cache = prepared.get("expanded_source_cache")
    if cache != rt.get("source_pair_run") or cache not in (None, EXPANDED_PAIR_RUN):
        raise ValueError("Source pair cache differs from the registered training inputs")
    pairs = (root if cache is None else project / "runs" / cache) / side / "source-pairs.pt"
    data = torch.load(str(pairs), weights_only=True, mmap=True)
    shape = (cfg["sampling"]["fit_per_receiver"] * data["groups"], WIDTH[side])
    if (data["clean"].shape != shape or data["disturbed"].shape != (2, *shape) or data["paired"].shape != (2, *shape)
            or any(data[key].dtype != torch.complex64 for key in ("clean", "disturbed", "paired"))):
        raise ValueError("The prepared native source-pair tensor contract differs")
    seed = cfg["source_screen"]["model_seed"]
    torch.cuda.reset_peak_memory_stats()
    source_access(rt, project, side)
    reader = training_recognizer(rt, side)
    model, evidence = fit("coupled", cfg, data["clean"].cuda(), data["disturbed"].cuda(),
                          data["groups"], MICRO[side], seed, reader=reader, waveform_reference=data["paired"].cuda())
    with (folder / "model.pt").open("xb") as stream:
        torch.save(dict(arm="coupled", recipe=cfg, state_dict=model.state_dict()), stream)
    write(folder / "fit.json", dict(status="WEIGHTS_FROZEN", code_commit=rt["code_commit"], arm=arm, seed=seed,
          source_role="U_s", initialization="fresh", training_recognizer=TEACHER_ID[side],
          training_recognizer_reads=1, training_reference_checkpoint_reads=0,
          source_tx_reads=0, source_v_reads=0, target_reads=0, gpu=os.environ["CUDA_VISIBLE_DEVICES"],
          peak_allocated_bytes=torch.cuda.max_memory_allocated(), peak_reserved_bytes=torch.cuda.max_memory_reserved(),
          recipe=cfg, **evidence))
    print("WEIGHTS_FROZEN", side, arm, flush=True)


def frozen_fit(folder, code, cfg):
    for arm in ARMS:
        evidence = read(folder / arm / "fit.json")
        expected = dict(status="WEIGHTS_FROZEN", arm=arm, code_commit=code, initialization="fresh",
                        training_recognizer_reads=1, training_reference_checkpoint_reads=0, source_tx_reads=0,
                        source_v_reads=0, target_reads=0, recipe=cfg, steps=cfg["optimizer"]["steps"])
        if any(evidence.get(k) != v for k, v in expected.items()) or not (folder / arm / "model.pt").is_file():
            raise ValueError("Every same-budget source arm must be frozen before prediction")


def model_readouts(raw, models):
    full = models["coupled"]
    result = full.restore(raw, transport=True)
    reference = models["reference"](raw)
    timing = result.timing
    anchor = timing.advance(raw)
    reference_residual = timing.advance(reference) - anchor
    residual = power(result.restored - anchor).sqrt()
    factor = residual / power(reference_residual).clamp_min(1e-16).sqrt()
    readouts = (reference, result.coarse, result.stages[0].restored,
                result.stages[-1].before_solve, result.restored,
                *(full.restore(raw, omit=key).restored
                  for key in ("gain", "physics", "temporal", "coarse", "timing", "phase", "budget")),
                anchor, anchor + factor * reference_residual,
                full.restore(raw, omit="phase_frame").restored)
    transport, phase_transport = [], []
    raw_rms = power(raw).clamp_min(1e-12).sqrt().squeeze(1)
    for stage in result.stages:
        proposed, solved, kept = stage.spectral, stage.solved_retained, stage.retained
        p = power(proposed).squeeze(1)
        rms = [power(delta).sqrt().squeeze(1) / raw_rms for delta in (proposed, solved, kept)]
        signed = [(proposed.conj() * delta).real.mean(-1) / p.clamp_min(1e-16) for delta in (solved, kept)]
        transport.append(torch.stack((*rms, *signed)))
        p0, p1, p2 = stage.phase_transport
        phase_rms = [power(delta).sqrt().squeeze(1) / raw_rms for delta in (p0, p1, p2)]
        kept_phase = (p0.conj() * p2).real.mean(-1) / power(p0).squeeze(1).clamp_min(1e-16)
        phase_transport.append(torch.stack((*phase_rms, kept_phase)))
    repair_stats = torch.cat((result.damage, result.edit_limit), dim=1)
    return (readouts, torch.stack(transport), timing.gate, residual.squeeze(-1) / raw_rms,
            repair_stats, torch.stack(phase_transport))


def benchmark(model, raw):
    for _ in range(32):
        model(raw)
    events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(100)]
    for start, end in events:
        start.record()
        model(raw)
        end.record()
    torch.cuda.synchronize()
    times = np.asarray([start.elapsed_time(end) for start, end in events])
    return dict(p50_ms=float(np.median(times)), p95_ms=float(np.quantile(times, .95)), batch=1, repeats=len(times))


def matched_source_v(project, side, ids, rx, screen):
    earlier = project / "runs" / SOURCE_PANEL / side
    proof = read(earlier / "prediction.json")
    if (proof["status"] != "PREDICTIONS_FROZEN" or proof["source_role"] != "V"
            or proof["target_reads"] != 0 or proof["source_truth_reads"] != 0):
        raise ValueError("Expected the earlier screen's frozen source-V packet identifiers")
    with np.load(earlier / "predictions.npz", allow_pickle=False) as archive:
        tested = archive["ids"]
    if len(tested) != proof["count"] or not np.isin(tested, ids).all():
        raise ValueError("Earlier and current source validation contracts differ")
    selected = np.flatnonzero(np.isin(ids, tested))
    counts = np.unique(rx[selected], return_counts=True)[1]
    if len(selected) != len(tested) or not np.all(counts == screen["validation_per_receiver"]):
        raise ValueError("The fixed paired source panel lost physical packets or receiver coverage")
    return selected


def load_frozen_reference(project, side, cfg):
    parent = project / "runs" / SOURCE_PANEL
    state = read(parent / "state.json")
    if state["status"] != "SOURCE_SCORED" or not state["truth_last"] or state["target_reads"]:
        raise ValueError("Expected an independently scored source-only reference")
    folder = parent / side / "coupled"
    old = read(folder / "fit.json")
    recipe = dict(cfg, model={k: v for k, v in cfg["model"].items()
                              if k not in ("local_spectral_prior", "stationary_inverse")},
                  loss={k: v for k, v in cfg["loss"].items() if k != "phase_supervision"},
                  teacher={k: v for k, v in cfg["teacher"].items()
                           if k not in ("paired_margin_cap", "canonical_pair_admission")})
    recipe.pop("carrier_gauge", None)
    recipe.pop("damage_in_carrier_frame", None)
    recipe.pop("proposal_gradient_projection", None)
    if "repair" in recipe["model"]:
        recipe["model"]["repair"] = {k: v for k, v in recipe["model"]["repair"].items()
                                     if k != "rotate_receiver_frame"}
    recipe["sampling"] = dict(recipe["sampling"], fit_per_receiver=BASE_PER_RECEIVER)
    expected = dict(code_commit=REFERENCE_COMMIT, status="WEIGHTS_FROZEN", initialization="fresh",
                    arm="coupled", source_role="U_s", recipe=recipe, source_tx_reads=0, source_v_reads=0,
                    training_recognizer=TEACHER_ID[side], training_reference_checkpoint_reads=0, target_reads=0)
    if any(old.get(k) != v for k, v in expected.items()):
        raise ValueError("The frozen comparison differs outside the registered model and training changes")
    return load_restorer(folder / "model.pt", device="cuda")


@torch.no_grad()
def predict(runtime, side):
    rt, project, root, cfg = spec(runtime)
    folder = root / side
    frozen_fit(folder, rt["code_commit"], cfg)
    prior.base.numerical_policy()
    models = {arm: load_restorer(folder / arm / "model.pt", device="cuda") for arm in ARMS}
    models["reference"] = load_frozen_reference(project, side, cfg)
    source_access(rt, project, side)
    reader = route.joint.source_teacher(rt, side, differentiable=False)
    ids, rx, days, archived, _ = prior.previous.combined_controls(project, side)
    cache = project / "runs" / overlap.RUN / side / "source-v-branches"
    contract = overlap.v_contract(rt, side, ids)
    index = read(cache / "index.json")
    if (index["status"] != "V_BRANCHES_FROZEN" or index["contract"] != contract
            or index["cases"] != list(prior.stage.VIEWS)
            or index["replayed_decisions"] != 2 * len(ids) * len(prior.stage.VIEWS)):
        raise ValueError("Expected same-packet validated source-V observations")
    screen = cfg["source_screen"]
    selected = matched_source_v(project, side, ids, rx, screen)
    controls = [prior.REUSED.index(key) for key in CONTROLS[1:]]
    selected_t = tensor(selected.astype(np.int64, copy=False), "cuda")
    predictions, changes, transport = [], [], []
    timing_summary, repair_summary, phase_summary = {}, {}, {}
    started = time.monotonic()
    batch_size = prior.stage.BATCH[side]
    for scene in VIEWS:
        native = overlap.load_scene(cache / f"{scene}.pt", contract, scene, "cuda")
        view_ix = prior.stage.VIEWS.index(scene)
        observed = native.received[selected_t]
        witness = np.asarray(reader(native.reference[selected_t[:batch_size]]).argmax(-1).tolist())
        if not np.array_equal(witness, archived[view_ix, controls[0], selected[:batch_size]]):
            raise ValueError("Frozen reader does not match archived control decisions")
        scene_predictions, scene_changes, scene_transport, scene_residual, scene_repair = [], [], [], [], []
        scene_phase = []
        timing_count = 0
        for raw in observed.split(batch_size):
            waves, passed, gate, residual, repair_stats, phase_transport = model_readouts(raw, models)
            packets = torch.cat((raw, *waves))
            if not bool(packets.isfinite().all() & passed.isfinite().all() & phase_transport.isfinite().all()):
                raise FloatingPointError("Nonfinite source-V deployment readout")
            decisions = torch.cat([reader(iq).argmax(-1) for iq in packets.split(batch_size)])
            scene_predictions.append(np.asarray(decisions.reshape(1 + len(waves), len(raw)).tolist(), dtype=np.int16))
            delta = (packets.reshape(1 + len(waves), *raw.shape) - raw).abs().square().mean(-1).sqrt()
            scene_changes.append(np.asarray((delta / power(raw).clamp_min(1e-12).sqrt().T).tolist(), dtype=np.float32))
            scene_transport.append(np.asarray(passed.tolist(), dtype=np.float32))
            timing_count += int(gate.sum().item())
            scene_residual.extend(residual.tolist())
            scene_repair.extend(repair_stats.tolist())
            scene_phase.append(np.asarray(phase_transport.tolist(), dtype=np.float32))
        scene_preds = np.concatenate(scene_predictions, axis=1)
        predictions.append(np.concatenate((scene_preds[:1], archived[view_ix, controls][:, selected],
                                           scene_preds[1:]), axis=0))
        changes.append(np.concatenate(scene_changes, axis=1))
        transport.append(np.concatenate(scene_transport, axis=-1))
        timing_summary[scene] = dict(shifted=timing_count,
                                     canonical_residual_rms_p50_p95=np.quantile(scene_residual, [.5, .95]).tolist())
        damage, cap = np.quantile(scene_repair, [.5, .95], axis=0).T.tolist()
        repair_summary[scene] = dict(damage_p50_p95=damage, cap_p50_p95=cap)
        phase_summary[scene] = np.quantile(np.concatenate(scene_phase, axis=-1), [.5, .95], axis=-1).tolist()
        print("SOURCE_V_PREDICTED", side, scene, len(selected), flush=True)
    latency = benchmark(models["coupled"], observed[:1])
    with (folder / "predictions.npz").open("xb") as stream:
        np.savez(stream, ids=ids[selected], rx=rx[selected], day=days[selected], decisions=np.stack(predictions),
                 relative_rms_edits=np.stack(changes), gain_transport=np.stack(transport))
    write(folder / "prediction.json", dict(status="PREDICTIONS_FROZEN", code_commit=rt["code_commit"], source_role="V",
          views=list(VIEWS), modes=list(MODES), count=len(selected), source_truth_reads=0, target_reads=0,
          change_modes=["raw", *READOUTS], gain_columns=list(TRANSPORT), latency=latency,
          timing=timing_summary, equal_edit_reference_frame="same_estimated_timing",
          residual_edit_cap_reference="phase_rotated_timing_anchor",
          repair=repair_summary,
          phase_transport=phase_summary,
          phase_transport_readout="component_of_stage_outputs_with_other_proposals_fixed",
          phase_columns=["proposal_rms", "after_cg_rms", "after_edit_cap_rms", "deployed_signed_fraction"],
          total_seconds=time.monotonic()-started, comparison_archive=prior.previous.previous.RUN,
          matched_source_panel=SOURCE_PANEL))
    print("SOURCE_PREDICTIONS_FROZEN", side, flush=True)


def frozen_predictions(folder, code, cfg):
    from experiments.pamf_lora_main.unified_inherited_v_truth import CLASSES_PER_SIDE

    frozen_fit(folder, code, cfg)
    evidence = read(folder / "prediction.json")
    expected = dict(status="PREDICTIONS_FROZEN", code_commit=code, views=list(VIEWS), modes=list(MODES),
                    source_role="V", source_truth_reads=0, target_reads=0)
    if any(evidence.get(k) != v for k, v in expected.items()):
        raise ValueError("Expected the complete truth-free source prediction matrix")
    with np.load(folder / "predictions.npz", allow_pickle=False) as matrices:
        ids, rx, day, decisions, edits, gains = (matrices[k] for k in
            ("ids", "rx", "day", "decisions", "relative_rms_edits", "gain_transport"))
    n = len(ids)
    if (n != evidence["count"] or len(np.unique(ids)) != n or rx.shape != (n,) or day.shape != (n,)
            or not np.all(np.unique(rx, return_counts=True)[1] == cfg["source_screen"]["validation_per_receiver"])
            or decisions.shape != (len(VIEWS), len(MODES), n) or decisions.min() < 0
            or decisions.max() >= CLASSES_PER_SIDE[folder.name]
            or edits.shape != (len(VIEWS), 1 + len(READOUTS), n)
            or gains.shape != (len(VIEWS), cfg["model"]["stages"], len(TRANSPORT), n)
            or not np.isfinite(edits).all() or not np.isfinite(gains).all()):
        raise ValueError("Invalid source-V prediction coverage")
    return ids, rx, day, decisions, edits, gains


def count_delta(candidate, control):
    repaired = int(np.sum(candidate & ~control))
    harmed = int(np.sum(~candidate & control))
    return dict(repaired=repaired, harmed=harmed, net=repaired-harmed,
                delta_pp=100. * (repaired-harmed) / len(candidate))


def score_result(truth, rx, day, decisions, edits, gains, cfg):
    screen = cfg["source_screen"]
    hits = decisions == truth
    common_misses = ~hits[:, :len(CONTROLS)].any(axis=1)
    rx_groups = [np.flatnonzero(rx == key) for key in np.unique(rx)]
    rng = np.random.default_rng(screen["bootstrap_seed"])
    draws = np.concatenate([rng.choice(group, (screen["draws"], len(group))) for group in rx_groups], axis=1)
    rows = {}
    for j, scene in enumerate(VIEWS):
        raw_hit = hits[j, 0]
        rows[scene] = {}
        for i, name in enumerate(MODES):
            correct = hits[j, i]
            values, counts = np.unique(decisions[j, i], return_counts=True)
            deltas = {}
            for k, ref in enumerate(MODES):
                ref_hit = hits[j, k]
                delta = correct.astype(np.int8) - ref_hit
                deltas[ref] = dict(count_delta(correct, ref_hit),
                                   ci95_pp=np.quantile(100 * delta[draws].mean(1), [.025, .975]).tolist())
            rows[scene][name] = dict(correct=int(correct.sum()), restored_common_misses=int(
                (correct & common_misses[j]).sum()), class_counts={str(v): int(c) for v, c in zip(values, counts)},
                largest_class_fraction=float(counts.max() / len(truth)), paired=deltas,
                disagreement_vs_coupled=int(np.sum(decisions[j, i] != decisions[j, MODES.index("coupled")])))
            for key, grouping in (("receiver", rx), ("tx", truth), ("day", day)):
                rows[scene][name][key] = {str(group): dict(
                    n=int((mask := grouping == group).sum()), correct=int(correct[mask].sum()),
                    vs_raw=count_delta(correct[mask], raw_hit[mask]),
                    vs_full=count_delta(correct[mask], hits[j, MODES.index("full"), mask]))
                    for group in np.unique(grouping)}
    coupled = hits[:, MODES.index("coupled")]
    hard = coupled[1:].mean(0)
    tests = {}
    for scene in VIEWS:
        candidate = rows[scene]["coupled"]["paired"]
        limit = screen["clean_noninferiority_pp"] if scene == "clean" else screen["low_view_noninferiority_pp"]
        strongest = max(CONTROLS, key=lambda key: rows[scene][key]["correct"])
        tests[scene] = dict(control=strongest, **candidate[strongest],
                            passed=candidate[strongest]["delta_pp"] >= -limit)
    for ref in ("reference", "half_strength_merge", "reference_equal_edit"):
        control_hits = hits[1:, MODES.index(ref)]
        delta = hard - control_hits.mean(0)
        ci = np.quantile(100 * delta[draws].mean(1), [.025, .975]).tolist()
        raw_correct = hits[1:, 0]
        harm_full = int((raw_correct & ~coupled[1:]).sum())
        harm_control = int((raw_correct & ~control_hits).sum())
        tests[f"hard_mean_vs_{ref}"] = dict(delta_pp=100 * float(delta.mean()), ci95_pp=ci,
            harmed_raw_correct=harm_full, control_harmed_raw_correct=harm_control,
            passed=ci[0] > 0. and harm_full <= harm_control)
    subgroup_failures = []
    for scene in VIEWS:
        scene_rows = rows[scene]
        for key in ("receiver", "tx"):
            for group, record in scene_rows["coupled"][key].items():
                strongest = max(CONTROLS, key=lambda ref: scene_rows[ref][key][group]["correct"])
                ref = scene_rows[strongest][key][group]
                delta = 100 * (record["correct"] - ref["correct"]) / record["n"]
                if record["n"] >= screen["subgroup_min_packets"] and delta < -screen["subgroup_max_drop_pp"]:
                    subgroup_failures.append(dict(scene=scene, group=group, kind=key, n=record["n"],
                                                  control=strongest, delta_pp=delta))
    for j, scene in enumerate(VIEWS):
        for i, name in enumerate(("raw", *READOUTS)):
            rows[scene][name]["rms_edits_p50_p95"] = np.quantile(edits[j, i], [.5, .95]).tolist()
    return dict(count=len(truth), scenes=rows, common_misses=dict(zip(VIEWS, common_misses.sum(1).tolist())),
                gain_transport_p50_p95=np.quantile(gains, [.5, .95], axis=-1).tolist(),
                screen=tests, subgroup_failures=subgroup_failures,
                passes=not subgroup_failures and all(t["passed"] for t in tests.values()))


def score(runtime):
    from experiments.pamf_lora_main.unified_inherited_v_truth import source_truth

    rt, project, root, cfg = spec(runtime)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or read(root / "state.json")["status"] != "PREDICTIONS_FROZEN":
        raise ValueError("Truth is available only to the independent scorer after both sides freeze")
    frozen = {side: frozen_predictions(root / side, rt["code_commit"], cfg) for side in GPUS}
    for side, (ids, rx, day, decisions, edits, gains) in frozen.items():
        labels = source_truth(project, side, ids, rx)
        result = score_result(labels, rx, day, decisions, edits, gains, cfg)
        write(root / side / "source-scores.json", dict(status="SOURCE_SCORED", truth_last=True,
              target_reads=0, **result))
        print("SOURCE_TRUTH_LAST_SCORED", side, result["passes"], flush=True)


def free_memory():
    rows = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
        text=True, timeout=15,
    )
    return dict(tuple(map(int, line.split(","))) for line in rows.splitlines())


def child(root, runtime, action, side=None, arm=None, gpu=None):
    args = [sys.executable, "-u", "-m", MODULE, action, str(runtime)]
    folder = root if side is None else root / side
    if side is not None:
        args.append(side)
    if arm is not None:
        args.append(arm)
        folder = folder / arm
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="" if gpu is None else str(gpu),
               OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="2")
    if gpu is not None and free_memory().get(gpu, 0) < MIN_FREE_MIB[side]:
        raise RuntimeError(f"GPU {gpu} lacks the reserved memory for {side}/{action}")
    with (folder / f"{action}.log").open("x", encoding="utf-8") as log:
        proc = subprocess.Popen(args, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        sys.stdout.write(f"WORKER {action} {side} {arm} pid {proc.pid} gpu {gpu}\n")
        sys.stdout.flush()
        if proc.wait():
            raise subprocess.CalledProcessError(proc.returncode, args)


def run_side(runtime, root, side, gpus):
    child(root, runtime, "prepare", side, gpu=gpus[0])
    child(root, runtime, "fit", side, "coupled", gpu=gpus[0])
    child(root, runtime, "predict", side, gpu=gpus[0])


def dispatch(runtime):
    rt, _, root, cfg = spec(runtime)
    gpus = rt.get("gpus", GPUS)
    flat = [gpu for values in gpus.values() for gpu in values]
    if (set(gpus) != set(GPUS) or any(len(cards) != len(ARMS) for cards in gpus.values())
            or len(set(flat)) != len(flat)):
        raise ValueError("Expected one distinct registered GPU per dataset with verified memory")
    free = free_memory()
    if any(free.get(gpu, 0) < MIN_FREE_MIB[side] for side in gpus for gpu in gpus[side]):
        raise ValueError("A registered GPU is below the side-specific free-memory floor")
    root.mkdir()
    atomic = window.training.write_atomic
    atomic(root / "state.json", dict(status="RUNNING", gpu_assignments=gpus, target_reads=0))
    for side in gpus:
        (root / side).mkdir()
        for arm in ARMS:
            (root / side / arm).mkdir()
    try:
        with ThreadPoolExecutor(max_workers=len(gpus)) as workers:
            jobs = [workers.submit(run_side, runtime, root, side, cards) for side, cards in gpus.items()]
            for job in jobs:
                job.result()
        for side in gpus:
            frozen_predictions(root / side, rt["code_commit"], cfg)
        atomic(root / "state.json", dict(status="PREDICTIONS_FROZEN", target_reads=0))
        child(root, runtime, "score")
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        atomic(root / "state.json", dict(status="TECHNICAL_FAILURE", reason=str(error), target_reads=0))
        raise
    result = {side: read(root / side / "source-scores.json")["passes"] for side in gpus}
    atomic(root / "state.json", dict(status="SOURCE_SCORED", passes=result, advance=all(result.values()),
                                    truth_last=True, target_reads=0))


def publish(repo, output, context, ssh_config):
    from experiments.pamf_lora_main.publish import release, release_commit

    ctx = read(context)
    rt = {key: ctx[key] for key in ("project", "python", "frozen_sources")}
    project = PurePosixPath(rt["project"])
    rt.update(run_id=RUN, runner=MODULE, code_commit=release_commit(repo), gpus=GPUS,
              source_pair_run=EXPANDED_PAIR_RUN,
              release_root=str(project / "releases" / f"{RUN}-release"), run_root=str(project / "runs" / RUN))
    release(repo, output, rt, ssh_config, archive_extras=("tools/r17_activation_factorization.py",))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    actions = cli.add_subparsers(dest="action", required=True)
    for name in ("dispatch", "prepare", "fit", "predict", "score", "publish"):
        parser = actions.add_parser(name)
        if name == "publish":
            for field in ("repo", "output", "context", "ssh-config"):
                parser.add_argument("--" + field, type=Path, required=True)
            continue
        parser.add_argument("runtime", type=Path)
        if name in ("prepare", "fit", "predict"):
            parser.add_argument("side", choices=tuple(GPUS))
        if name == "fit":
            parser.add_argument("arm", choices=ARMS)
    args = vars(cli.parse_args())
    name = args.pop("action")
    dict(dispatch=dispatch, prepare=prepare, fit=fit_arm, predict=predict, score=score, publish=publish)[name](**args)


if __name__ == "__main__":
    main()
