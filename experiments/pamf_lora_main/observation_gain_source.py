
"""N607 Phase1 source screen with four matched restoration arms and separate truth-last scoring."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
import time

import numpy as np
import torch

from experiments.cric_dura_comparison.io import tensor

from . import shared_iq_restorer_source as shared
from .observation_gain import (
    ARMS, GAIN_ARMS, OBSERVATION_ARMS, ObservationGainRestorer, equal_edit, load_observation_restorer, rms,
)
from .observation_gain_train import SCENES, fit, fit_pairs, simulate_packet
from .shared_iq_restorer import channels


RUN = "20261205-phase1-observation-gain-lora-wisig-s2026120541-r03"
RECOVERY_RUN = "20261205-phase1-observation-gain-lora-wisig-s2026120541-r04"
FIT_COMMIT = "2133ad20d92f2ea916d5ecd7b9cc2cea6ce4c124"
PAIRED_RUN = "20261205-phase1-observation-gain-lora-wisig-s2026120541-r02"
MODULE = "experiments.pamf_lora_main.observation_gain_source"
RECIPE = Path(__file__).with_name("observation_gain_recipe.json")
VIEWS = shared.VIEWS
CONTROLS = (*shared.CONTROLS, "legacy_reference")
READOUTS = (*ARMS, "gain_off", "fixed_rms", "physics_off", "coarse", "stage1_prior", "stage1_solution",
            "stage2_prior", *(
    f"{arm}_{suffix}" for arm in OBSERVATION_ARMS
    for suffix in ("equal_prior", "prior_equal", "equal_legacy", "legacy_equal")
))
TRANSPORT = ("noise_rms", "normal_equation_rhs_edit_rms", "solved_edit_rms", "signed_retention")
FIT_ORDER = (*OBSERVATION_ARMS, "residual", "physics", "prior")
TRAJECTORY_CONTRASTS = ("gain_off", "physics_off")
TRAJECTORY_COLUMNS = ("residual_delta_rms", "prior_delta_rms", "solution_delta_rms", "noise_delta_rms", "residual_cosine")
read, write = shared.read, shared.write
atomic = shared.window.training.write_atomic
LEGACY_RUN = "20261203-phase1-shared-iq-coupled-source-s2026120312-r26"


def spec(runtime):
    rt = read(runtime)
    project, root = Path(rt["project"]), Path(rt["run_root"])
    run_id = rt["run_id"]
    if run_id not in (RUN, RECOVERY_RUN) or root != project / "runs" / run_id:
        raise ValueError("Expected the immutable registered source run")
    if rt.get("pair_source_run") not in (None, PAIRED_RUN):
        raise ValueError("Unexpected source U pair origin")
    expected_fit = RUN if run_id == RECOVERY_RUN else None
    if rt.get("fit_source_run") != expected_fit:
        raise ValueError("Unexpected source weight origin")
    return rt, project, root, read(RECIPE)


def fit_on_device(runtime, side, arm):
    rt, project, root, cfg = spec(runtime)
    if rt["run_id"] == RECOVERY_RUN:
        raise ValueError("This recovery only reads frozen weights")
    shared.prior.base.numerical_policy()
    folder = root / side / arm
    prep = read(root / side / "prepare.json")
    if prep != preparation_contract(cfg, rt.get("pair_source_run")):
        raise ValueError("Expected the fixed source-U IQ and disturbance-only pairing contract")
    torch.cuda.reset_peak_memory_stats()
    pair_folder = project / "runs" / rt["pair_source_run"] / side if rt.get("pair_source_run") else root / side
    data = torch.load(str(pair_folder / "paired.pt"), weights_only=True, map_location="cpu", mmap=True)
    n = 5 * cfg["sampling"]["fit_per_receiver"]
    width = shared.WIDTH[side]
    expected = dict(clean=(n, width), reference=(n, width), signal=(n, width),
                    observed=(n, 2, width), noise=(n, 2, width), causal=(n,))
    if set(data) != set(expected) or any(data[key].shape != shape for key, shape in expected.items()):
        raise ValueError("Malformed native source-U pair tensors")
    data = {key: value.cuda() for key, value in data.items()}
    seed = cfg["source_screen"]["model_seed"]
    model, metrics = fit(arm, cfg, data, 5, shared.MICRO[side], seed)
    with (folder / "model.pt").open("xb") as stream:
        torch.save(dict(arm=arm, recipe=cfg, state_dict=model.state_dict()), stream)
    write(folder / "fit.json", dict(status="WEIGHTS_FROZEN", commit=rt["code_commit"], arm=arm, seed=seed,
          source_role="U_s", recognizer_reads=0, source_truth_reads=0, source_v_reads=0, target_reads=0,
          initialization="fresh", peak_allocated_bytes=torch.cuda.max_memory_allocated(), **metrics))
    print("WEIGHTS_FROZEN", side, arm, flush=True)


def preparation_contract(cfg, origin=None):
    contract = dict(status="SOURCE_PAIRS_READY", source_role="U_s", source_truth_reads=0, source_v_reads=0,
                    target_reads=0, recognizer_reads_for_fit=0, sampling=cfg["sampling"],
                    clean_reference="known_capture_offset_and_constant_phase", same_signal_and_agc=True)
    if origin is not None:
        contract["pair_source_run"] = origin
    return contract


def packets(source, ids, side):
    return shared.route.joint.source_io.packet_arrays(source, ids, side)


@torch.no_grad()
def prepare(runtime, side):
    rt, project, root, cfg = spec(runtime)
    if rt["run_id"] == RECOVERY_RUN:
        raise ValueError("This recovery only reads frozen weights")
    shared.prior.base.numerical_policy()
    folder = root / side
    source, ids, rx = shared.source_access(rt, project, side)
    policy = cfg["sampling"]
    fit_count, held_count = policy["fit_per_receiver"], policy["oracle_per_receiver"]
    rng = np.random.default_rng(policy["selection_seed"])
    receivers = np.unique(rx)
    selected = np.stack([rng.choice(ids[rx == receiver], fit_count + held_count, replace=False)
                         for receiver in receivers])
    fit_ids, held = selected[:, :fit_count].ravel(), selected[:, fit_count:].ravel()
    fit_rx = np.repeat(receivers, fit_count)
    if np.intersect1d(fit_ids, held).size or len(np.unique(selected)) != selected.size:
        raise ValueError("Oracle packets overlap model fitting")
    first = shared.source_iq_tensor(packets(source, fit_ids[:2], side), "cuda")
    model = ObservationGainRestorer(cfg["model"]).cuda().eval()
    native = first if side == "lora" else channels(first)
    restored = model(native)
    torch.testing.assert_close(restored, native, atol=2e-6, rtol=2e-6)
    # This reader is used only for the no-query smoke and frozen inference, never by fit.
    reader = shared.route.joint.source_teacher(rt, side, differentiable=False)
    logits = reader(model(first))
    if logits.shape != (len(first), shared.prior.lag.parent.gain.validation.CLASSES_PER_SIDE[side]) or not bool(logits.isfinite().all()):
        raise ValueError("Invalid frozen default head or native source IQ")
    del reader, model, logits
    print("REAL_CHECKPOINT_NO_QUERY_SMOKE_PASS", side, flush=True)

    slots = np.tile(np.arange(fit_count), len(receivers))
    scenes, causal = slots % len(SCENES), (slots // len(SCENES)) % 2 == 1
    selection = dict(fit_ids=fit_ids, fit_rx=fit_rx, scenes=scenes, causal=causal, oracle_ids=held,
                     oracle_rx=np.repeat(receivers, held_count))
    origin = rt.get("pair_source_run")
    if origin is not None:
        donor = project / "runs" / origin / side
        if read(donor / "prepare.json") != preparation_contract(cfg) or not (donor / "paired.pt").is_file():
            raise ValueError("Reused IQ pairs differ from the preregistered source U contract")
        with np.load(donor / "source-selection.npz", allow_pickle=False) as frozen:
            if set(frozen.files) != set(selection) or any(not np.array_equal(frozen[key], value)
                                                           for key, value in selection.items()):
                raise ValueError("Reused pairs must match the registered physical ID, scene and timing matrix")
        with (donor / "source-selection.npz").open("rb") as source_file, (folder / "source-selection.npz").open("xb") as dest:
            shutil.copyfileobj(source_file, dest)
        write(folder / "prepare.json", preparation_contract(cfg, origin))
        print("SOURCE_PAIRS_REUSED", side, origin, len(fit_ids), flush=True)
        return
    data = fit_pairs(packets(source, fit_ids, side), fit_ids, fit_rx, scenes, causal, shared.NATIVE_RF_HZ[side],
                     policy, rt["release_root"])
    data["causal"] = tensor(causal)
    if not all(bool(value.isfinite().all()) for value in data.values()):
        raise FloatingPointError("Nonfinite source-U pair")
    torch.testing.assert_close(data["observed"], data["signal"][:, None, :] + data["noise"],
                               atol=3e-7, rtol=3e-7)
    with (folder / "paired.pt").open("xb") as stream:
        torch.save(data, stream)
    with (folder / "source-selection.npz").open("xb") as stream:
        np.savez(stream, **selection)
    write(folder / "prepare.json", preparation_contract(cfg))
    print("SOURCE_PAIRS_READY", side, len(fit_ids), flush=True)


def frozen_fit(folder, code, cfg):
    result = {}
    for arm in ARMS:
        row = read(folder / arm / "fit.json")
        expected = dict(status="WEIGHTS_FROZEN", arm=arm, commit=code, initialization="fresh",
                        recognizer_reads=0, source_truth_reads=0, source_v_reads=0, target_reads=0,
                        seed=cfg["source_screen"]["model_seed"], steps=cfg["optimizer"]["steps"])
        if any(row.get(key) != value for key, value in expected.items()) or not (folder / arm / "model.pt").is_file():
            raise ValueError("Expected every source-only arm to be frozen at the same update budget")
        result[arm] = row
    if result["prior"]["parameter_count"] != result["observation"]["parameter_count"]:
        raise ValueError("The two real-gain arms must have equal trainable capacity")
    return result


class OracleBatch:
    """CPU simulator actions used only in held-out source counterfactuals."""

    def __init__(self, actions):
        self.actions = actions

    def _map(self, value, *, adjoint):
        array = np.asarray(value.detach().tolist(), dtype=np.complex64)
        outputs = [action.adjoint_iq(iq) if adjoint else action(iq)
                   for action, iq in zip(self.actions, array, strict=True)]
        return shared.source_iq_tensor(np.asarray(outputs, dtype=np.complex64), value.device)

    def apply(self, value):
        return self._map(value, adjoint=False)

    def adjoint(self, value):
        return self._map(value, adjoint=True)


def held_out_oracle(rt, side, project, folder, model, reader, cfg):
    source, _, _ = shared.source_access(rt, project, side)
    with np.load(folder / "source-selection.npz", allow_pickle=False) as manifest:
        ids, rx = manifest["oracle_ids"], manifest["oracle_rx"]
    originals = packets(source, ids, side)
    policy = cfg["sampling"]
    report = {}
    for scene in VIEWS[1:]:
        summary = {name: [] for name in ("raw", "learned", "known_noise", "known_noise_and_action")}
        noise_cos, noise_rms, truth_rms = [], [], []
        for start in range(0, len(ids), shared.MICRO[side]):
            stop = start + shared.MICRO[side]
            data = [simulate_packet(packet, row, receiver, scene, i % 2 == 1,
                                    *shared.NATIVE_RF_HZ[side], policy, split="oracle", oracle=True)
                    for i, (packet, row, receiver) in enumerate(
                        zip(originals[start:stop], ids[start:stop], rx[start:stop], strict=True), start)]
            to_gpu = lambda values: shared.source_iq_tensor(np.stack(values), "cuda")
            clean, _, received, _, noise, actions = zip(*data, strict=True)
            raw, truth_noise = to_gpu(received)[:, 0], to_gpu(noise)[:, 0]
            learned = model._restore(raw)
            oracle_noise = model._restore(raw, known_noise=truth_noise).restored
            oracle_both = model._restore(raw, known_noise=truth_noise, known_action=OracleBatch(actions)).restored
            clean_class = reader(to_gpu(clean)).argmax(-1)
            for key, wave in zip(summary, (raw, learned.restored, oracle_noise, oracle_both), strict=True):
                summary[key].extend((reader(wave).argmax(-1) == clean_class).tolist())
            for stage in learned.stages:
                product = (stage.noise.conj() * truth_noise).real.mean(-1, keepdim=True)
                noise_cos.extend((product / (rms(stage.noise) * rms(truth_noise))).flatten().tolist())
                noise_rms.extend((rms(stage.noise) / rms(raw)).flatten().tolist())
                truth_rms.extend((rms(truth_noise) / rms(raw)).flatten().tolist())
        hits = {name: np.asarray(mask) for name, mask in summary.items()}
        report[scene] = dict(packets=len(ids), metric="frozen_clean_class_agreement", truth_reads=0,
                             matched={key: int(mask.sum()) for key, mask in hits.items()},
                             known_noise_vs_learned=shared.count_delta(hits["known_noise"], hits["learned"]),
                             known_action_vs_estimated=shared.count_delta(hits["known_noise_and_action"],
                                                                        hits["known_noise"]),
                             noise_cosine_p50_p95=np.quantile(noise_cos, [.5, .95]).tolist(),
                             estimated_noise_rms_p50_p95=np.quantile(noise_rms, [.5, .95]).tolist(),
                             known_noise_rms_p50_p95=np.quantile(truth_rms, [.5, .95]).tolist())
    return report


def fitted_side(rt, project, root, side):
    origin = rt.get("fit_source_run")
    if origin is not None:
        return project / "runs" / origin / side, FIT_COMMIT
    return root / side, rt["code_commit"]


def trajectory_changes(raw, baseline, counterfactual):
    scale = rms(raw)
    statistics = []
    for on, off in zip(baseline.stages, counterfactual.stages, strict=True):
        magnitudes = [rms(left - right) / scale for left, right in zip(on.trajectory, off.trajectory, strict=True)]
        other_noise = torch.zeros_like(on.noise) if off.noise is None else off.noise
        difference = rms(on.noise - other_noise) / scale
        a, b = on.trajectory[0], off.trajectory[0]
        cosine = (a.conj() * b).real.mean(-1, keepdim=True) / (rms(a) * rms(b))
        statistics.append(torch.cat((*magnitudes, difference, cosine.clamp(-1., 1.)), dim=-1))
    return torch.stack(statistics)


@torch.no_grad()
def predict(runtime, side):
    rt, project, root, cfg = spec(runtime)
    shared.prior.base.numerical_policy()
    folder = root / side
    fitted, fit_code = fitted_side(rt, project, root, side)
    frozen_fit(fitted, fit_code, cfg)
    models = {arm: load_observation_restorer(fitted / arm / "model.pt", "cuda") for arm in ARMS}
    # The historical WiSig default head lives in its registered source release.
    shared.source_access(rt, project, side)
    reader = shared.route.joint.source_teacher(rt, side, differentiable=False)
    ids, rx, day, archived, _ = shared.prior.previous.combined_controls(project, side)
    selected = shared.matched_source_v(project, side, ids, rx, cfg["source_screen"])
    cache = project / "runs" / shared.overlap.RUN / side / "source-v-branches"
    contract = shared.overlap.v_contract(rt, side, ids)
    manifest = read(cache / "index.json")
    if manifest["status"] != "V_BRANCHES_FROZEN" or manifest["contract"] != contract:
        raise ValueError("Expected the validated same-packet source-V observations")
    legacy_folder = project / "runs" / LEGACY_RUN / side
    legacy_meta = read(legacy_folder / "prediction.json")
    if (legacy_meta["status"] != "PREDICTIONS_FROZEN" or legacy_meta["source_role"] != "V"
            or legacy_meta["target_reads"] or legacy_meta["source_truth_reads"]):
        raise ValueError("Expected truth-free frozen legacy reference")
    with np.load(legacy_folder / "predictions.npz", allow_pickle=False) as legacy_np:
        if not np.array_equal(legacy_np["ids"], ids[selected]):
            raise ValueError("Legacy source panel differs")
        legacy_decision = legacy_np["decisions"][:, legacy_meta["modes"].index("reference")]
    legacy = shared.load_frozen_reference(project, side, read(shared.RECIPE))
    indices = tensor(selected.astype(np.int64, copy=False), "cuda")
    cols = [shared.prior.REUSED.index(key) for key in shared.CONTROLS[1:]]
    decisions, edits, transport, traces = [], [], [], []
    batch = shared.prior.stage.BATCH[side]
    for view_idx, scene in enumerate(VIEWS):
        frame = shared.overlap.load_scene(cache / f"{scene}.pt", contract, scene, "cuda")
        scene_idx = shared.prior.stage.VIEWS.index(scene)
        observed = frame.received[indices]
        witness = np.asarray(reader(frame.reference[indices[:batch]]).argmax(-1).tolist())
        if not np.array_equal(witness, archived[scene_idx, cols[0], selected[:batch]]):
            raise ValueError("Frozen original head differs from archived source control")
        scene_decisions, scene_edits, scene_transport, scene_traces = [], [], [], []
        for raw in observed.split(batch):
            gain = {arm: models[arm]._restore(raw, transport=True, capture=arm == "observation") for arm in GAIN_ARMS}
            base = models["observation"]
            fixed = base._restore(raw, gain_mode="fixed_rms").restored
            off = base._restore(raw, gain_mode="off", capture=True)
            no_solve = base._restore(raw, physics_off=True, capture=True)
            on = gain["observation"]
            _, prior_one, solved_one = on.stages[0].trajectory
            _, prior_two, _ = on.stages[1].trajectory
            trace = torch.stack([trajectory_changes(raw, on, target) for target in (off, no_solve)])
            reference = legacy(raw)
            matched = []
            for arm in OBSERVATION_ARMS:
                candidate = gain[arm].restored
                matched.extend(equal_edit(raw, candidate, gain["prior"].restored))
                matched.extend(equal_edit(raw, candidate, reference))
            waves = torch.stack((raw, models["residual"](raw), models["physics"](raw),
                                 *(gain[arm].restored for arm in GAIN_ARMS), off.restored, fixed, no_solve.restored,
                                 on.coarse, prior_one, solved_one, prior_two, *matched))
            passed = torch.stack([torch.stack([stage.transport for stage in gain[arm].stages])
                                  for arm in GAIN_ARMS])
            if not bool(waves.isfinite().all() & passed.isfinite().all() & trace.isfinite().all()):
                raise FloatingPointError("Nonfinite frozen source-V prediction")
            scene_decisions.append(np.asarray(torch.stack([reader(wave).argmax(-1) for wave in waves]).tolist(), dtype=np.int16))
            scene_edits.append(np.asarray((rms(waves - raw) / rms(raw)).squeeze(-1).tolist(), dtype=np.float32))
            scene_transport.append(np.asarray(passed.tolist(), dtype=np.float32))
            scene_traces.append(np.asarray(trace.tolist(), dtype=np.float32))
        pred = np.concatenate(scene_decisions, axis=-1)
        historical = archived[scene_idx, cols][:, selected]
        decisions.append(np.concatenate((pred[:1], historical, legacy_decision[view_idx:view_idx+1], pred[1:]), axis=0))
        edits.append(np.concatenate(scene_edits, axis=-1))
        transport.append(np.concatenate(scene_transport, axis=2))
        traces.append(np.concatenate(scene_traces, axis=2))
        print("SOURCE_V_PREDICTED", side, scene, len(selected), flush=True)
    oracle = held_out_oracle(rt, side, project, fitted, models["observation"], reader, cfg)
    write(folder / "oracle.json", oracle)
    with (folder / "predictions.npz").open("xb") as stream:
        np.savez(stream, ids=ids[selected], rx=rx[selected], day=day[selected], decisions=np.stack(decisions),
                 edits=np.stack(edits), transport=np.stack(transport), trajectory=np.stack(traces))
    write(folder / "prediction.json", dict(status="PREDICTIONS_FROZEN", commit=rt["code_commit"],
          fit_commit=fit_code, fit_source_run=rt.get("fit_source_run"), source_role="V", source_truth_reads=0,
          target_reads=0, count=len(selected), views=list(VIEWS),
          modes=list((*CONTROLS, *READOUTS)), transport=list(TRANSPORT), transport_arms=list(GAIN_ARMS),
          trajectory_contrasts=list(TRAJECTORY_CONTRASTS), trajectory_columns=list(TRAJECTORY_COLUMNS),
          batch1_latency={arm: shared.benchmark(models[arm], observed[:1]) for arm in OBSERVATION_ARMS}))
    print("SOURCE_PREDICTIONS_FROZEN", side, flush=True)


def frozen_predictions(folder, code, cfg, *, fitted=None, fit_code=None):
    from .unified_inherited_v_truth import CLASSES_PER_SIDE

    frozen_fit(fitted or folder, fit_code or code, cfg)
    proof = read(folder / "prediction.json")
    modes = (*CONTROLS, *READOUTS)
    expected = dict(status="PREDICTIONS_FROZEN", source_role="V", commit=code, source_truth_reads=0,
                    fit_commit=fit_code or code, target_reads=0, count=5 * cfg["source_screen"]["validation_per_receiver"],
                    views=list(VIEWS), modes=list(modes), transport_arms=list(GAIN_ARMS))
    if any(proof.get(key) != value for key, value in expected.items()):
        raise ValueError("Incomplete, incompatible or truth-exposed prediction")
    n = proof["count"]
    with np.load(folder / "predictions.npz", allow_pickle=False) as saved:
        ids, rx, day, decisions, edits, transport, trajectory = (saved[key] for key in
            ("ids", "rx", "day", "decisions", "edits", "transport", "trajectory"))
    if (ids.shape != (n,) or len(np.unique(ids)) != n or rx.shape != (n,) or day.shape != (n,)
            or len(np.unique(rx)) != 5 or np.any(np.unique(rx, return_counts=True)[1] != n // 5)
            or decisions.shape != (len(VIEWS), len(modes), n) or decisions.min() < 0
            or decisions.max() >= CLASSES_PER_SIDE[folder.name]
            or edits.shape != (len(VIEWS), 1 + len(READOUTS), n)
            or transport.shape != (len(VIEWS), len(GAIN_ARMS), 2, n, len(TRANSPORT))
            or trajectory.shape != (len(VIEWS), len(TRAJECTORY_CONTRASTS), 2, n, len(TRAJECTORY_COLUMNS))
            or not np.isfinite(edits).all() or not np.isfinite(transport).all() or not np.isfinite(trajectory).all()):
        raise ValueError("Invalid source V coverage or diagnostics")
    return ids, rx, day, decisions, edits, transport, trajectory


def source_scores(truth, rx, day, decisions, edits, transport, trajectory, cfg):
    modes = (*CONTROLS, *READOUTS)
    screen = cfg["source_screen"]
    hit = dict(zip(modes, (decisions == truth).transpose(1, 0, 2), strict=True))
    rng = np.random.default_rng(screen["bootstrap_seed"])
    groups = [np.flatnonzero(rx == receiver) for receiver in np.unique(rx)]
    draws = np.concatenate([rng.choice(group, (screen["draws"], len(group))) for group in groups], axis=-1)
    rows = {}
    tests = {arm: {} for arm in OBSERVATION_ARMS}
    failures = {arm: [] for arm in OBSERVATION_ARMS}
    strongest_controls = CONTROLS[:-1]
    common_misses = ~np.logical_or.reduce([hit[key] for key in strongest_controls[1:]])
    for i, scene in enumerate(VIEWS):
        row = rows[scene] = {}
        strongest = max(strongest_controls, key=lambda name: hit[name][i].sum())
        for name in modes:
            correct = hit[name][i]
            comparisons = {}
            for ref in ("raw", strongest, "physics", "prior", "observation", "fixed_rms", "gain_off", "physics_off"):
                delta = correct.astype(np.int8) - hit[ref][i]
                comparisons[ref] = dict(shared.count_delta(correct, hit[ref][i]),
                                        ci95_pp=np.quantile(delta[draws].mean(-1) * 100, [.025, .975]).tolist())
            groups_by_kind = {}
            for kind, grouping in (("rx", rx), ("tx", truth), ("day", day)):
                sliced = groups_by_kind[kind] = {}
                for group in np.unique(grouping):
                    mask = grouping == group
                    ctrl = max(strongest_controls, key=lambda key: hit[key][i, mask].sum())
                    delta = shared.count_delta(correct[mask], hit[ctrl][i, mask])
                    sliced[str(group)] = dict(count=int(mask.sum()), correct=int(correct[mask].sum()),
                                              control=ctrl, **delta)
                    if (name in OBSERVATION_ARMS and kind != "day" and mask.sum() >= screen["subgroup_min_packets"]
                            and delta["delta_pp"] < -screen["subgroup_max_drop_pp"]):
                        failures[name].append(dict(scene=scene, kind=kind, group=str(group), **sliced[str(group)]))
            row[name] = dict(correct=int(correct.sum()), missed_by_old_controls=int(common_misses[i].sum()),
                             repaired_common_misses=int((correct & common_misses[i]).sum()),
                             paired=comparisons, **groups_by_kind)
            if name in ("raw", *READOUTS):
                row[name]["relative_edit_rms_p50_p95"] = np.quantile(
                    edits[i, ("raw", *READOUTS).index(name)], [.5, .95]).tolist()
        bound = screen["clean_noninferiority_pp" if i == 0 else "low_view_noninferiority_pp"]
        for arm in OBSERVATION_ARMS:
            comparison = row[arm]["paired"][strongest]
            tests[arm][scene] = dict(control=strongest, passed=comparison["delta_pp"] >= -bound, **comparison)

    for arm in OBSERVATION_ARMS:
        for candidate, reference in (
            (arm, "prior"), (f"{arm}_equal_prior", f"{arm}_prior_equal"),
            (arm, "half_strength_merge"), (arm, "legacy_reference"),
            (f"{arm}_equal_legacy", f"{arm}_legacy_equal"),
        ):
            a, b = hit[candidate][1:], hit[reference][1:]
            delta = a.mean(0) - b.mean(0)
            ci = np.quantile(delta[draws].mean(-1) * 100, [.025, .975]).tolist()
            harm_a, harm_b = (int((hit["raw"][1:] & ~x).sum()) for x in (a, b))
            tests[arm][f"hard_{candidate}_vs_{reference}"] = dict(delta_pp=100 * float(delta.mean()), ci95_pp=ci,
                harmed_raw_correct=harm_a, control_harmed_raw_correct=harm_b, passed=ci[0] > 0 and harm_a <= harm_b)
    return dict(count=len(truth), scenes=rows, screen=tests, subgroup_failures=failures,
                gain_transport_p50_p95=np.quantile(transport, [.5, .95], axis=3).tolist(),
                trajectory_p50_p95=np.quantile(trajectory, [.5, .95], axis=3).tolist(),
                passes={arm: not failures[arm] and all(test["passed"] for test in tests[arm].values())
                        for arm in OBSERVATION_ARMS})


def score(runtime):
    from .unified_inherited_v_truth import source_truth

    rt, project, root, cfg = spec(runtime)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or read(root / "state.json")["status"] != "PREDICTIONS_FROZEN":
        raise ValueError("The independent CPU scorer must follow full prediction freeze")
    sides = read_frozen_sides(rt, project, root, cfg)
    for side, (ids, rx, day, decisions, edits, transport, trajectory) in sides.items():
        truth = source_truth(project, side, ids, rx)
        result = source_scores(truth, rx, day, decisions, edits, transport, trajectory, cfg)
        write(root / side / "source-scores.json", dict(status="SOURCE_SCORED", truth_last=True, target_reads=0, **result))
        print("SOURCE_TRUTH_LAST_SCORED", side, result["passes"], flush=True)


def read_frozen_sides(rt, project, root, cfg):
    result = {}
    for side in shared.WIDTH:
        fitted, code = fitted_side(rt, project, root, side)
        result[side] = frozen_predictions(root / side, rt["code_commit"], cfg, fitted=fitted, fit_code=code)
    return result


def child(root, runtime, command, side=None, arm=None, gpu=None):
    args = [sys.executable, "-u", "-m", MODULE, command, str(runtime)]
    folder = root
    if side is not None:
        args.append(side)
        folder /= side
    if arm is not None:
        args.append(arm)
        folder /= arm
    if gpu is not None and shared.free_memory().get(gpu, 0) < shared.MIN_FREE_MIB[side]:
        raise RuntimeError(f"GPU {gpu} lacks registered free memory for {side}/{command}/{arm}")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="" if gpu is None else str(gpu),
               OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="2")
    with (folder / f"{command}.log").open("x", encoding="utf-8") as log:
        worker = subprocess.Popen(args, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        print("WORKER", command, side, arm, worker.pid, gpu, flush=True)
        if worker.wait():
            raise RuntimeError(f"{command}/{side}/{arm} failed. See {log.name}")


def run_side(root, runtime, side, cards):
    child(root, runtime, "prepare", side, gpu=cards[0])

    def two_arms(gpu, arms):
        for arm in arms:
            child(root, runtime, "fit", side, arm, gpu=gpu)

    with ThreadPoolExecutor(max_workers=len(cards)) as pool:
        jobs = [pool.submit(two_arms, gpu, FIT_ORDER[i::len(cards)]) for i, gpu in enumerate(cards)]
        for job in jobs:
            job.result()
    child(root, runtime, "predict", side, gpu=cards[0])


def dispatch(runtime):
    rt, project, root, cfg = spec(runtime)
    gpus = rt["gpus"]
    recovery = rt.get("fit_source_run") is not None
    gpu_counts = (1,) if recovery else (2, 3)
    if (set(gpus) != set(shared.WIDTH) or any(len(cards) not in gpu_counts for cards in gpus.values())
            or len({gpu for cards in gpus.values() for gpu in cards}) != sum(map(len, gpus.values()))):
        raise ValueError("Expected distinct registered GPUs for the requested lifecycle")
    free = shared.free_memory()
    if any(free.get(gpu, 0) < shared.MIN_FREE_MIB[side] for side, cards in gpus.items() for gpu in cards):
        raise ValueError("Insufficient free GPU memory before dispatch")
    root.mkdir()
    atomic(root / "state.json", dict(status="RUNNING", gpu_assignments=gpus, target_reads=0))
    try:
        for side in gpus:
            (root / side).mkdir()
            if not recovery:
                for arm in ARMS:
                    (root / side / arm).mkdir()

        def execute_side(side, cards):
            if not recovery:
                run_side(root, runtime, side, cards)
                return
            fit_dir, fit_code = fitted_side(rt, project, root, side)
            deadline = time.monotonic() + 3600.
            while True:
                if all((fit_dir / arm / "fit.json").is_file() for arm in ARMS):
                    try:
                        frozen_fit(fit_dir, fit_code, cfg)
                        break
                    except json.JSONDecodeError:
                        # The parent may still be writing its final fit record.
                        pass
                if read(fit_dir.parent / "state.json")["status"] == "TECHNICAL_FAILURE" or time.monotonic() >= deadline:
                    raise RuntimeError(f"Missing frozen training artifacts for {side} from the registered parent")
                time.sleep(15.)
            child(root, runtime, "predict", side, gpu=cards[0])

        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs = [pool.submit(execute_side, side, cards) for side, cards in gpus.items()]
            for job in jobs:
                job.result()
        read_frozen_sides(rt, project, root, cfg)
        atomic(root / "state.json", dict(status="PREDICTIONS_FROZEN", target_reads=0))
        child(root, runtime, "score")
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        atomic(root / "state.json", dict(status="TECHNICAL_FAILURE", reason=str(exc), target_reads=0))
        raise
    passes = {side: read(root / side / "source-scores.json")["passes"] for side in gpus}
    advance = [arm for arm in OBSERVATION_ARMS if all(side[arm] for side in passes.values())]
    atomic(root / "state.json", dict(status="SOURCE_SCORED", passes=passes, advance=advance,
                                     truth_last=True, target_reads=0))


def publish(repo, output, context, ssh_config):
    from .publish import release, release_commit

    ctx = read(context)
    rt = {key: ctx[key] for key in ("project", "python", "frozen_sources", "gpus")}
    project = PurePosixPath(rt["project"])
    run_id = RECOVERY_RUN if ctx.get("fit_source_run") == RUN else RUN
    rt.update(run_id=run_id, runner=MODULE, code_commit=release_commit(repo), pair_source_run=ctx.get("pair_source_run"),
              fit_source_run=ctx.get("fit_source_run"),
              release_root=str(project / "releases" / f"{run_id}-release"), run_root=str(project / "runs" / run_id))
    release(repo, output, rt, ssh_config, archive_extras=("tools/r17_activation_factorization.py",))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    for name in ("prepare", "fit", "predict", "score", "dispatch", "publish"):
        sub = actions.add_parser(name)
        if name == "publish":
            for arg in ("repo", "output", "context", "ssh-config"):
                sub.add_argument("--" + arg, type=Path, required=True)
        else:
            sub.add_argument("runtime", type=Path)
            if name in ("prepare", "fit", "predict"):
                sub.add_argument("side", choices=tuple(shared.WIDTH))
            if name == "fit":
                sub.add_argument("arm", choices=ARMS)
    args = vars(parser.parse_args())
    action = args.pop("action")
    if action in ("prepare", "predict"):
        # Pin the simulator used by paired supervision and oracle replay before readers activate old releases.
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "code"))
        from leo_practical import channel
        if Path(channel.__file__).resolve().parents[1] != Path(__file__).resolve().parents[2] / "code":
            raise RuntimeError("Source pairing and oracle replay require the committed simulator")
    dict(prepare=prepare, fit=fit_on_device, predict=predict, score=score, dispatch=dispatch, publish=publish)[action](**args)


if __name__ == "__main__":
    main()
