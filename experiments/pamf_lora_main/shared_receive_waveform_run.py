"""Matched source screen and truth-last diagnostics for shared receive-waveform recovery."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
import time

import numpy as np
import torch

from experiments.cric_dura_comparison.io import read, tensor, write

from . import observation_gain_exact_source_v_action as exact
from .observation_gain import rms
from .observation_gain_action_components import oracle_batch
from .observation_gain_train import fit_pairs, simulate_packet
from .shared_iq_restorer import apply_precision, power, proximal
from .shared_receive_waveform import (
    ARMS, CG_STEPS, SOLVE_STRENGTH, SharedReceiveWaveform, gain_projection, render_gain,
)
from .shared_receive_waveform_train import SEED, STEPS, fit


RUN = "20261206-phase1-shared-receive-waveform-lora-wisig-s2026120541-r02"
RECOVERY_RUN = "20261206-phase1-shared-receive-waveform-lora-wisig-s2026120541-r03"
FIT_COMMIT = "5fbebfed8186d4d35428f87d66860a04cd35badb"
MODULE = "experiments.pamf_lora_main.shared_receive_waveform_run"
PAIR_RUN = "20261205-phase1-observation-gain-lora-wisig-s2026120541-r02"
replay = exact.replay
protocol = replay.protocol
shared = replay.shared
atomic = replay.atomic
PANEL_RUN = protocol.GAIN_RESIDUAL_RUN
CONTROLS = ("raw", "full", "other", "half_strength_merge")
VIEWS = tuple(exact.VIEWS)
DIAG = ("s_learned", "s_exact", "g_oracle", "solve_learned_both", "solve_exact_s",
        "solve_exact_a", "solve_exact_both")
READOUTS = ("q", "fixed_gain", "equal_rms_gain", "learned_gain", "coherence_off", *ARMS,
            *(f"{arm}_signal" for arm in ARMS))
MIN_FREE_MIB = {"lora": 6144, "wisig": 3072}
MICROBATCH = {"lora": 4, "wisig": 20}
PREDICTION_BATCH = {"lora": 8, "wisig": 32}


def spec(runtime):
    rt = read(runtime)
    project = Path(rt["project"])
    name = rt["run_id"]
    root = project / "runs" / name
    if (name not in (RUN, RECOVERY_RUN) or Path(rt["run_root"]) != root
            or Path(rt["release_root"]) != project / "releases" / (name + "-release")):
        raise ValueError("Expected the registered immutable source run")
    return rt, project, root


def weight_origin(rt):
    if rt["run_id"] == RUN:
        return rt
    parent, _, _ = spec(Path(rt["project"]) / "releases" / (RUN + "-release") / "runtime.json")
    if (parent["run_id"], parent["code_commit"]) != (RUN, FIT_COMMIT):
        raise ValueError("Recovery requires the exact original same-side source-U training release")
    return parent


def simulator(rt):
    code = (Path(rt["release_root"]) / "code").resolve()
    sys.path.insert(0, str(code))
    from leo_practical import channel

    if Path(channel.__file__).resolve().parents[1] != code:
        raise RuntimeError("The source simulator must come from the committed release")


def pairs(project, side):
    parent = project / "runs" / PAIR_RUN / side
    proof = read(parent / "prepare.json")
    if (proof["status"] != "SOURCE_PAIRS_READY" or proof["source_role"] != "U_s"
            or any(proof[k] != 0 for k in ("source_truth_reads", "source_v_reads", "target_reads",
                                          "recognizer_reads_for_fit")) or not proof["same_signal_and_agc"]):
        raise ValueError("Only registered source-U disturbance pairs may be reused")
    data = torch.load(str(parent / "paired.pt"), weights_only=True, map_location="cpu", mmap=True)
    return parent, proof, data


@torch.no_grad()
def prepare(runtime, side):
    rt, project, root = spec(runtime)
    if rt["run_id"] != RUN:
        raise ValueError("Prediction recovery does not prepare new training data")
    simulator(rt)
    shared.prior.base.numerical_policy()
    parent, proof, data = pairs(project, side)
    source, legal_ids, legal_rx = shared.source_access(rt, project, side)
    with np.load(parent / "source-selection.npz", allow_pickle=False) as selection:
        ids, rx, scenes, causal = (selection[k] for k in ("fit_ids", "fit_rx", "scenes", "causal"))
    positions = {key: val for key, val in zip(legal_ids.tolist(), legal_rx.tolist(), strict=True)}
    if (len(np.unique(ids)) != len(ids) or len(ids) != 5 * proof["sampling"]["fit_per_receiver"]
            or any(positions.get(key) != value for key, value in zip(ids.tolist(), rx.tolist(), strict=True))
            or data["clean"].shape != (len(ids), shared.WIDTH[side])
            or not np.array_equal(data["causal"].tolist(), causal)):
        raise ValueError("Physical source-U identities or native shape do not match the registered pairs")
    smoke = data["clean"][:2].cuda()
    reader = shared.route.joint.source_teacher(rt, side, differentiable=False)
    model = SharedReceiveWaveform("refined").cuda().eval()
    result = model(smoke)
    if not torch.isfinite(result).all() or not torch.isfinite(reader(result)).all():
        raise FloatingPointError("Invalid real-checkpoint source-only smoke")
    del model, reader
    print("REAL_CHECKPOINT_NO_QUERY_SMOKE_PASS", side, flush=True)

    raw = protocol.original.packets(source, ids, side)
    policy = dict(proof["sampling"], disturbance_seed=2026120752, receiver_seed=2026120753,
                  noise_seed=2026120754)
    alternate = fit_pairs(raw, ids, rx, (scenes + 3) % 6, ~causal, shared.NATIVE_RF_HZ[side],
                          policy, rt["release_root"])
    torch.testing.assert_close(alternate["clean"], data["clean"], atol=5e-6, rtol=5e-6)
    torch.testing.assert_close(alternate["observed"], alternate["signal"][:, None] + alternate["noise"],
                               atol=5e-7, rtol=5e-7)
    if not all(value.isfinite().all() for value in alternate.values()):
        raise FloatingPointError("Invalid alternate source action")
    with (root / side / "alternate.pt").open("xb") as stream:
        torch.save(alternate, stream)
    write(root / side / "prepare.json", dict(status="SOURCE_PAIRS_READY", pair_origin=PAIR_RUN,
          count=len(ids), source_role="U_s", alternate_policy=policy, target_reads=0,
          source_truth_reads=0, source_v_reads=0, source_fit_recognizer_reads=0))
    print("SOURCE_PAIRS_READY", side, len(ids), flush=True)


def train(runtime, side, arm):
    rt, project, root = spec(runtime)
    if rt["run_id"] != RUN:
        raise ValueError("Prediction recovery does not refit weights")
    shared.prior.base.numerical_policy()
    _, _, data = pairs(project, side)
    prepared = read(root / side / "prepare.json")
    if prepared["status"] != "SOURCE_PAIRS_READY" or prepared["count"] != len(data["clean"]):
        raise ValueError("Expected completed source-only pairing")
    alternate = torch.load(str(root / side / "alternate.pt"), weights_only=True, map_location="cpu", mmap=True)
    torch.cuda.reset_peak_memory_stats()
    model, metrics = fit(arm, SEED, data, alternate, MICROBATCH[side])
    out = root / side / arm
    with (out / "model.pt").open("xb") as stream:
        torch.save(model.state_dict(), stream)
    write(out / "fit.json", dict(status="WEIGHTS_FROZEN", code_commit=rt["code_commit"], side=side,
          arm=arm, seed=SEED, source_role="U_s", target_reads=0, source_v_reads=0,
          source_truth_reads=0, recognizer_reads=0, peak_allocated_bytes=torch.cuda.max_memory_allocated(),
          **metrics))
    print("WEIGHTS_FROZEN", side, arm, flush=True)


def load_model(rt, side, arm, *, device="cuda", seed=SEED):
    out = Path(rt["run_root"]) / side / arm
    proof = read(out / "fit.json")
    required = dict(status="WEIGHTS_FROZEN", code_commit=rt["code_commit"], side=side, arm=arm,
                    seed=seed, steps=STEPS, source_role="U_s", target_reads=0, source_v_reads=0,
                    source_truth_reads=0, recognizer_reads=0)
    if any(proof.get(key) != value for key, value in required.items()):
        raise ValueError("Expected matching frozen source-U weights")
    model = SharedReceiveWaveform(arm).to(device)
    model.load_state_dict(torch.load(out / "model.pt", map_location=device, weights_only=True))
    return model.eval()


def source_panel(project, side):
    parent_rt, _, parent, cfg = protocol.spec(
        project / "releases" / (PANEL_RUN + "-release") / "runtime.json")
    ids, rx, day, _, _, controls = protocol.frozen(parent_rt, project, parent, cfg, side)
    names = tuple(protocol.original.CONTROLS) + tuple(protocol.original.READOUTS)
    if controls.shape[1] != len(names):
        raise ValueError("Frozen panel control columns differ from registered source inference")
    cols = [names.index(name) for name in CONTROLS]
    return ids, rx, day, controls[:, cols], cfg


def readouts(models, raw):
    scale = rms(raw)
    y = raw / scale
    base = models["one_way"]
    state = base.observation(y)
    q, basis, _, signal, *_ = state
    constant = y + (q - y) * (rms(signal - y) / rms(q - y))
    waves = [q, render_gain(q, basis, torch.full_like(state.gain, -.5)), constant, signal,
             base.observation(y, coherence_enabled=False).signal]
    results = {arm: model.stages(y, state if arm == "one_way" else model.observation(y))[-1]
               for arm, model in models.items()}
    waves.extend(item.waveform for item in results.values())
    waves.extend(item.signal for item in results.values())
    return [wave * scale for wave in waves]


def counterfactual(model, raw, canonical, signal, oracle):
    scale = rms(raw)
    observed, canonical, signal = raw / scale, canonical / scale, signal / scale
    state = model.observation(observed)
    prior = model.stages(observed, state)[-1].prior
    gain = gain_projection(state.basis, signal - state.q, state.gain)
    waves = [state.signal, signal, render_gain(state.q, state.basis, gain)]
    summary = {}
    for action_label, action in (("learned", state.action), ("exact", oracle)):
        for signal_label, estimate in (("learned", state.signal), ("exact", signal)):
            value = proximal(prior, estimate, action, SOLVE_STRENGTH, CG_STEPS, state.precision)
            waves.append(value)
            key = f"{action_label}_a_{signal_label}_s"
            summary[key + "_x_nmse"] = normalized_error(value, canonical)
            summary[key + "_internal_nmse"] = normalized_error(action.apply(value), estimate)
    summary.update(q_nmse=normalized_error(state.q, signal), s_nmse=normalized_error(state.signal, signal),
                   gain_oracle_s_nmse=normalized_error(waves[2], signal),
                   ax_ref_nmse=normalized_error(state.action.apply(canonical), signal))
    return [wave * scale for wave in waves], summary


def normalized_error(estimate, target):
    return (power(estimate - target) / power(target).clamp_min(1e-10)).flatten().tolist()


def intervention_metrics(models, raw, canonical, signal):
    scale = rms(raw)
    y, canonical, signal = raw / scale, canonical / scale, signal / scale
    metrics = {}
    for arm, model in models.items():
        state = model.observation(y)
        first, final = model.stages(y, state)
        delta = final.signal - state.signal
        coupled = final.action.adjoint(apply_precision(delta, state.precision))
        for stage, restored in enumerate((first, final), 1):
            prefix = f"{arm}_stage{stage}"
            metrics[prefix + "_signal_nmse"] = normalized_error(restored.signal, signal)
            metrics[prefix + "_operator_nmse"] = normalized_error(restored.action.apply(canonical), signal)
            metrics[prefix + "_waveform_nmse"] = normalized_error(restored.waveform, canonical)
            metrics[prefix + "_internal_nmse"] = normalized_error(restored.projected, restored.signal)
        metrics[f"{arm}_gain_delta_rms"] = power(delta).sqrt().flatten().tolist()
        metrics[f"{arm}_cross_term_rms"] = power(coupled).sqrt().flatten().tolist()
    return metrics


@torch.no_grad()
def predict(runtime, side):
    rt, project, root = spec(runtime)
    simulator(rt)
    shared.prior.base.numerical_policy()
    fit_rt = weight_origin(rt)
    models = {arm: load_model(fit_rt, side, arm) for arm in ARMS}
    shared.source_access(rt, project, side)
    reader = shared.route.joint.source_teacher(rt, side, differentiable=False)
    ids, rx, day, controls, _ = source_panel(project, side)

    def classify(wave):
        logits = reader(wave)
        if logits.shape != (len(wave), shared.prior.lag.parent.gain.validation.CLASSES_PER_SIDE[side]) or not logits.isfinite().all():
            raise FloatingPointError("Invalid source V frozen recognition output")
        return logits.argmax(-1).tolist()

    if rt["run_id"] == RECOVERY_RUN:
        _, _, training_pair = pairs(project, side)
        smoke = training_pair["clean"][:2].cuda()
        for model in models.values():
            classify(model(smoke))
        print("REAL_CHECKPOINT_NO_QUERY_SMOKE_PASS", side, flush=True)

    all_ids, *_ = shared.prior.previous.combined_controls(project, side)
    rows = np.flatnonzero(np.isin(all_ids, ids))
    if not np.array_equal(all_ids[rows], ids):
        raise ValueError("Source V panel identity differs from the validated model input cache")
    indices = tensor(rows.astype(np.int64, copy=False))
    contract = shared.overlap.v_contract(rt, side, all_ids)
    cache = project / "runs" / shared.overlap.RUN / side / "source-v-branches"
    subset = exact.panel(rx)
    subset_indices = tensor(subset.astype(np.int64, copy=False))
    clean, renderer = replay.replay_inputs(project, side, ids[subset], rx[subset], day[subset], with_action=True)
    decisions, diagnostics, summary = [], [], {}
    for index, scene in enumerate(VIEWS):
        frame = shared.overlap.load_scene(cache / f"{scene}.pt", contract, scene, "cpu")
        observed = frame.received[indices]
        batch = PREDICTION_BATCH[side]
        predictions = [[classify(raw.cuda()), *(classify(wave) for wave in readouts(models, raw.cuda()))]
                       for raw in observed.split(batch)]
        predictions = np.concatenate(predictions, axis=-1).astype(np.int16)
        if not np.array_equal(predictions[0], controls[index, 0]):
            raise ValueError("Raw decisions must match the original frozen source control")
        decisions.append(np.concatenate((controls[index], predictions[1:])))
        cases, metrics = [], {}
        for start in range(0, len(subset), batch):
            stop = min(start + batch, len(subset))
            y = observed.index_select(0, subset_indices[start:stop])
            traces = (exact.traced_packet(clean[j], np.asarray(row.tolist(), dtype=np.complex64),
                                          scene, lambda j=j: renderer(j, scene))
                      for j, row in enumerate(y, start))
            known_s, operators, references, errors = zip(*traces, strict=True)
            s, x = [shared.source_iq_tensor(np.asarray(value, dtype=np.complex64), "cuda")
                    for value in (known_s, references)]
            raw = y.cuda()
            waves, measures = counterfactual(models["one_way"], raw, x, s, oracle_batch(operators))
            measures.update(intervention_metrics(models, raw, x, s), operator_trace_error=errors)
            cases.append([classify(wave) for wave in waves])
            for key, val in measures.items():
                metrics.setdefault(key, []).extend(val)
        diagnostics.append(np.concatenate(cases, axis=-1).astype(np.int16))
        summary[scene] = {key: np.quantile(val, [.1, .5, .9]).tolist() for key, val in metrics.items()}
        print("SOURCE_V_PREDICTED", side, scene, len(ids), flush=True)

    timing = timing_panel(project, side, models, classify, clean, ids[subset], rx[subset])
    folder = root / side
    with (folder / "predictions.npz").open("xb") as stream:
        np.savez(stream, ids=ids, rx=rx, day=day, decisions=np.stack(decisions),
                 diagnostic_rows=subset, diagnostics=np.stack(diagnostics), timing=timing)
    write(folder / "prediction.json", dict(status="PREDICTIONS_FROZEN", code_commit=rt["code_commit"],
          fit_run=fit_rt["run_id"], fit_commit=fit_rt["code_commit"],
          count=len(ids), views=list(VIEWS), modes=list((*CONTROLS, *READOUTS)), diagnostic_modes=list(DIAG),
          diagnostic_count=len(subset), source_truth_reads=0, target_reads=0, waveform_metrics=summary))


@torch.no_grad()
def timing_panel(project, side, models, classify, clean, ids, receivers):
    """Same physical packets and draws in the two simulator aperture conventions."""
    _, proof, _ = pairs(project, side)
    output = [[], []]
    for raw, key, rx in zip(clean, ids, receivers, strict=True):
        for slot, retained in enumerate((False, True)):
            _, _, y, s, _ = simulate_packet(raw, key, rx, "practical_low_urban", retained,
                                           *shared.NATIVE_RF_HZ[side], proof["sampling"], split="V-delay")
            output[slot].append(np.stack((y[0], s)))
    decisions = []
    for pairs_by_packet in output:
        waves = shared.source_iq_tensor(np.asarray(pairs_by_packet, dtype=np.complex64), "cuda")
        prediction = []
        for batch in waves.split(PREDICTION_BATCH[side]):
            raw, signal = batch.unbind(1)
            prediction.append([classify(raw), classify(signal), *(classify(net(raw)) for net in models.values())])
        decisions.append(np.concatenate(prediction, axis=-1))
    return np.asarray(decisions, dtype=np.int16)


def frozen(rt, side):
    folder = Path(rt["run_root"]) / side
    proof = read(folder / "prediction.json")
    required = dict(status="PREDICTIONS_FROZEN", code_commit=rt["code_commit"], count=600,
                    views=list(VIEWS), modes=list((*CONTROLS, *READOUTS)), diagnostic_modes=list(DIAG),
                    diagnostic_count=120, target_reads=0, source_truth_reads=0)
    if rt["run_id"] == RECOVERY_RUN:
        required.update(fit_run=RUN, fit_commit=FIT_COMMIT)
    if any(proof.get(key) != value for key, value in required.items()):
        raise ValueError("Missing frozen full source and diagnostic prediction coverage")
    with np.load(folder / "predictions.npz", allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files}
    if (arrays["decisions"].shape != (len(VIEWS), len(CONTROLS) + len(READOUTS), 600)
            or arrays["diagnostics"].shape != (len(VIEWS), len(DIAG), 120)
            or arrays["timing"].shape != (2, 2 + len(ARMS), 120)
            or not np.array_equal(arrays["diagnostic_rows"], exact.panel(arrays["rx"]))):
        raise ValueError("Incomplete source frozen arrays")
    return proof, arrays


def paired(a, b, draws):
    result = shared.count_delta(a.reshape(-1), b.reshape(-1))
    delta = (a.astype(np.int8) - b).reshape(-1, a.shape[-1]).mean(0)
    result["ci95_pp"] = np.quantile(100. * delta[draws].mean(-1), [.025, .975]).tolist()
    return result


def bootstrap(rx, policy):
    rng = np.random.default_rng(policy["bootstrap_seed"])
    cells = [np.flatnonzero(rx == name) for name in np.unique(rx)]
    return np.concatenate([rng.choice(cell, (policy["draws"], len(cell))) for cell in cells], axis=1)


def score_side(truth, data, proof, policy):
    rx, day, subset = (data[k] for k in ("rx", "day", "diagnostic_rows"))
    mode_hits = dict(zip(proof["modes"], (data["decisions"] == truth).transpose(1, 0, 2), strict=True))
    draws, small_draws = bootstrap(rx, policy), bootstrap(rx[subset], policy)
    strongest = [max(CONTROLS, key=lambda mode: mode_hits[mode][j].sum()) for j in range(len(VIEWS))]
    baseline = np.stack([mode_hits[arm][j] for j, arm in enumerate(strongest)])
    scene_results, failures = {}, {arm: [] for arm in ARMS}
    for j, scene in enumerate(VIEWS):
        hits = {mode: values[j] for mode, values in mode_hits.items()}
        oracle = dict(zip(DIAG, data["diagnostics"][j] == truth[subset], strict=True))
        groups = {}
        common = ~(hits["full"] | hits["other"])
        for arm in ARMS:
            group = {}
            for label, values in (("rx", rx), ("tx", truth), ("day", day)):
                cells = {}
                for value in np.unique(values):
                    keep = values == value
                    cell = dict(packets=int(keep.sum()), **shared.count_delta(hits[arm][keep], baseline[j, keep]))
                    cells[str(value)] = cell
                    if label != "day" and cell["packets"] >= policy["subgroup_min_packets"] and cell["delta_pp"] < -policy["subgroup_max_drop_pp"]:
                        failures[arm].append(f"{scene}/{label}/{value}")
                group[label] = cells
            groups[arm] = group
            tolerance = policy["clean_noninferiority_pp"] if j == 0 else policy["low_view_noninferiority_pp"]
            if paired(hits[arm], baseline[j], draws)["delta_pp"] < -tolerance:
                failures[arm].append(f"{scene}/noninferiority")
        scene_results[scene] = dict(
            strongest=strongest[j], counts={mode: int(value.sum()) for mode, value in hits.items()},
            against_strong={arm: paired(hits[arm], baseline[j], draws) for arm in ARMS},
            waveform_increment={arm: paired(hits[arm], hits[f"{arm}_signal"], draws) for arm in ARMS},
            feedback_increment=paired(hits["two_way"], hits["one_way"], draws),
            action_refinement_increment=paired(hits["refined"], hits["two_way"], draws),
            readout_vs_q={mode: paired(hits[mode], hits["q"], draws) for mode in READOUTS[1:5]},
            repaired_both_wrong={arm: int((hits[arm] & common).sum()) for arm in ARMS}, groups=groups,
            oracle_counts={mode: int(value.sum()) for mode, value in oracle.items()},
            oracle_deltas={mode: paired(value, oracle["solve_learned_both"], small_draws)
                           for mode, value in oracle.items()},
        )
    for arm in ARMS:
        scores = mode_hits[arm][1:]
        raw = mode_hits["raw"][1:]
        if paired(scores, raw, draws)["ci95_pp"][0] <= 0:
            failures[arm].append("low_scenes/no_confirmed_gain_vs_raw")
        if np.sum(raw & ~scores) > np.sum(raw & ~baseline[1:]):
            failures[arm].append("low_scenes/more_raw_correct_packets_lost")
    timing = {label: {mode: int((data["timing"][i, j] == truth[subset]).sum())
                      for j, mode in enumerate(("raw", "exact_signal", *ARMS))}
              for i, label in enumerate(("compensated", "retained"))}
    return dict(results=scene_results, timing=timing, waveform_metrics=proof["waveform_metrics"],
                failures=failures, passes={arm: not issues for arm, issues in failures.items()})


def score(runtime):
    from .unified_inherited_v_truth import source_truth

    rt, project, root = spec(runtime)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or read(root / "state.json")["status"] != "PREDICTIONS_FROZEN":
        raise ValueError("Independent CPU scoring requires both frozen source V panels")
    matrices = {side: frozen(rt, side) for side in shared.WIDTH}
    for side, (proof, data) in matrices.items():
        ids, rx, day, _, cfg = source_panel(project, side)
        if any(not np.array_equal(data[key], value) for key, value in (("ids", ids), ("rx", rx), ("day", day))):
            raise ValueError("Source V physical IDs differ from the preregistered prediction frame")
        scores = score_side(source_truth(project, side, ids, rx), data, proof, cfg["source_screen"])
        write(root / side / "source-scores.json", dict(status="SOURCE_SCORED", truth_last=True, target_reads=0,
              packets=len(ids), **scores))
        print("SOURCE_V_SCORED", side, scores["passes"], flush=True)


def child(root, runtime, command, *, side=None, arm=None, gpu=None):
    args = [sys.executable, "-u", "-m", MODULE, command, str(runtime)]
    folder = root
    for value in (side, arm):
        if value is not None:
            args.append(value)
            folder /= value
    if gpu is not None and shared.free_memory().get(gpu, 0) < MIN_FREE_MIB[side]:
        raise RuntimeError(f"GPU {gpu} is below the registered free memory for {side}/{command}")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="" if gpu is None else str(gpu),
               OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="2")
    with (folder / f"{command}.log").open("x", encoding="utf-8") as log:
        worker = subprocess.Popen(args, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        print("WORKER", command, side, arm, worker.pid, gpu, flush=True)
        if worker.wait():
            raise RuntimeError(f"{command}/{side}/{arm} failed: {log.name}")


def dispatch(runtime):
    rt, project, root = spec(runtime)
    cards = rt["gpus"]
    recovering = rt["run_id"] == RECOVERY_RUN
    slots = 1 if recovering else len(ARMS)
    free = shared.free_memory()
    if (set(cards) != set(shared.WIDTH) or any(len(gpus) != slots for gpus in cards.values())
            or len(set(sum(cards.values(), []))) != 2 * slots
            or any(free.get(gpu, 0) < MIN_FREE_MIB[side] for side, gpus in cards.items() for gpu in gpus)):
        raise ValueError("Each registered worker requires adequate memory on its assigned GPU")
    root.mkdir()
    state = root / "state.json"
    atomic(state, dict(status="RUNNING", gpus=cards, target_reads=0))
    for side in cards:
        (root / side).mkdir()
        if not recovering:
            for arm in ARMS:
                (root / side / arm).mkdir()

    def each_side(side):
        gpus = cards[side]
        if not recovering:
            child(root, runtime, "prepare", side=side, gpu=gpus[0])
            with ThreadPoolExecutor(max_workers=len(ARMS)) as pool:
                jobs = [pool.submit(child, root, runtime, "train", side=side, arm=arm, gpu=gpu)
                        for arm, gpu in zip(ARMS, gpus, strict=True)]
                for job in jobs:
                    job.result()
        child(root, runtime, "predict", side=side, gpu=gpus[0])

    try:
        if recovering:
            original = Path(weight_origin(rt)["run_root"])
            deadline = time.monotonic() + 3600.
            atomic(state, dict(status="WAIT_ORIGINAL_FROZEN_FITS", target_reads=0, fit_run=RUN))
            while read(original / "state.json")["status"] == "RUNNING" and time.monotonic() < deadline:
                time.sleep(15.)
            terminal = read(original / "state.json")
            if (terminal["status"] != "TECHNICAL_FAILURE" or terminal["target_reads"] != 0
                    or not all((original / side / arm / "fit.json").is_file() for side in cards for arm in ARMS)):
                raise ValueError("Recovery requires the terminal original attempt and all six frozen fits")
            atomic(state, dict(status="RUNNING", gpus=cards, target_reads=0, fit_run=RUN))
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(each_side, cards))
        for side in cards:
            frozen(rt, side)
        atomic(state, dict(status="PREDICTIONS_FROZEN", target_reads=0))
        child(root, runtime, "score")
    except (ValueError, OSError, RuntimeError) as error:
        atomic(state, dict(status="TECHNICAL_FAILURE", target_reads=0, reason=str(error)))
        raise
    passes = {side: read(root / side / "source-scores.json")["passes"] for side in cards}
    advance = [arm for arm in ARMS if all(panel[arm] for panel in passes.values())]
    atomic(state, dict(status="SOURCE_SCORED", truth_last=True, target_reads=0, passes=passes, advance=advance))


def publish(repo, output, context, ssh_config):
    from .publish import release, release_commit

    ctx = read(context)
    rt = {key: ctx[key] for key in ("project", "python", "frozen_sources", "gpus")}
    project = PurePosixPath(rt["project"])
    releases, runs = project / "releases", project / "runs"
    rt.update(run_id=RECOVERY_RUN, runner=MODULE, code_commit=release_commit(repo), run_root=str(runs / RECOVERY_RUN),
              release_root=str(releases / (RECOVERY_RUN + "-release")),
              external_releases=list(map(str, (runs / PAIR_RUN, runs / PANEL_RUN,
                                              releases / (PANEL_RUN + "-release"), runs / RUN,
                                              releases / (RUN + "-release")))))
    release(repo, output, rt, ssh_config, archive_extras=("tools/r17_activation_factorization.py",))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    for name in ("prepare", "train", "predict", "score", "dispatch", "publish"):
        sub = actions.add_parser(name)
        if name == "publish":
            for arg in ("repo", "output", "context", "ssh-config"):
                sub.add_argument("--" + arg, type=Path, required=True)
            continue
        sub.add_argument("runtime", type=Path)
        if name in ("prepare", "train", "predict"):
            sub.add_argument("side", choices=tuple(shared.WIDTH))
        if name == "train":
            sub.add_argument("arm", choices=ARMS)
    args = vars(parser.parse_args())
    action = args.pop("action")
    dict(prepare=prepare, train=train, predict=predict, score=score, dispatch=dispatch, publish=publish)[action](**args)


if __name__ == "__main__":
    main()
