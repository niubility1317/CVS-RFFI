"""Frozen source-only interventions for the shared receive-waveform restorer."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys

import numpy as np
import torch
from torch.nn import functional as F

from experiments.cric_dura_comparison.io import read, tensor, write

from . import observation_gain_exact_source_v_action as exact
from . import shared_receive_waveform_run as source
from .observation_gain import rms
from .observation_gain_action_components import oracle_batch
from .observation_gain_train import simulate_packet
from .shared_iq_restorer import power, proximal
from .shared_receive_waveform import BANDS, GAIN_LIMITS, SOLVE_STRENGTH, band_mean, render_gain, repeat_context


RUN = "20261206-diagnostic-receive-waveform-trajectories-lora-wisig-s2026120541-r01"
MODULE = "experiments.pamf_lora_main.receive_waveform_diagnostics"
ARMS = ("one_way", "two_way", "refined")
VIEWS = source.VIEWS
AXES = ("learned", "exact_s", "exact_a", "exact_both")
IDENTITY_MODES = ("raw", "learned_p1", "learned_p2", "learned_x2", "two_way_p1", "two_way_p2", "refined_p1",
                  "refined_p2", *(f"{prior}_{w}_{solve}" for prior in ("raw", "p1", "p2")
                                  for w in ("unit", "learned") for solve in ("analytic", "cg2", "converged")))
AXIS_MODES = ("raw", "q", "learned_s", "old_gain_opt", "withdraw_gain_opt", "exact_s", "inverse_raw", "inverse_s",
              *(f"last_{name}" for name in AXES), *(f"full_{name}_x1" for name in AXES),
              *(f"full_{name}_x2" for name in AXES))
TIMING_MODES = ("retained_raw", "compensated_raw", "corrected_raw_observed_only", "retained_s",
                "compensated_s", "corrected_s_observed_only", "retained_model", "corrected_model_observed_only")


def spec(runtime):
    rt = read(runtime)
    project = Path(rt["project"])
    root = project / "runs" / RUN
    if (rt["run_id"] != RUN or Path(rt["run_root"]) != root
            or Path(rt["release_root"]) != project / "releases" / (RUN + "-release")):
        raise ValueError("Expected the registered immutable frozen-intervention run")
    return rt, project, root


def fitted_origin(project):
    prior, _, root = source.spec(project / "releases" / (source.RECOVERY_RUN + "-release") / "runtime.json")
    state = read(root / "state.json")
    if state.get("status") != "SOURCE_SCORED" or state.get("truth_last") is not True or state.get("target_reads") != 0:
        raise ValueError("Expected the scored, target-free source interventions and exact weight lineage")
    return prior, source.weight_origin(prior)


class Identity:
    @staticmethod
    def apply(x):
        return x

    adjoint = apply


def solve_identity(prior, observed, precision, steps=2):
    error = torch.fft.fft(prior - observed, norm="ortho") / (1 + SOLVE_STRENGTH * precision)
    analytic = observed + torch.fft.ifft(error, norm="ortho")
    return (analytic, proximal(prior, observed, Identity(), SOLVE_STRENGTH, steps, precision),
            proximal(prior, observed, Identity(), SOLVE_STRENGTH, 24, precision))


def reference_gain(basis, target, maximum):
    """Exact per-band least squares, with no dose assigned to a zero basis."""
    energy = band_mean(basis.abs().square())
    cross = band_mean((basis.conj() * torch.fft.fft(target, norm="ortho")).real)
    value = torch.where(energy > 0, cross / energy.clamp_min(torch.finfo(energy.dtype).tiny),
                        torch.ones_like(energy))
    return value.clamp(GAIN_LIMITS[0], maximum)


def normalized_error(wave, reference):
    return power(wave - reference) / power(reference).clamp_min(1e-10)


def append_metrics(store, values):
    for name, value in values.items():
        store.setdefault(name, []).extend(value.detach().flatten().tolist() if torch.is_tensor(value) else value)


def quantiles(values):
    return dict(count=len(values), p10_p50_p90=np.quantile(values, [.1, .5, .9], axis=0).tolist(),
                max=np.max(values, axis=0).tolist()) if len(values) else dict(count=0, p10_p50_p90=[], max=[])


def wave_metrics(waves, measured, canonical):
    stats = {}
    for name, wave in waves.items():
        stats[name + "/canonical_nmse"] = normalized_error(wave, canonical)
        stats[name + "/edit_rms"] = power(wave - measured).sqrt() / rms(measured)
    return stats


def identity_readouts(models, raw):
    scale = rms(raw)
    y = raw / scale
    main = models["one_way"]
    state = main.observation(y)
    first, final = main.stages(y, state)
    waves = dict(raw=y, learned_p1=first.prior, learned_p2=final.prior, learned_x2=final.waveform)
    for name in ("two_way", "refined"):
        model = models[name]
        stages = model.stages(y, model.observation(y))
        waves[f"{name}_p1"], waves[f"{name}_p2"] = (stage.prior for stage in stages)
    stats = {}
    for key, prior in (("raw", y), ("p1", first.prior), ("p2", final.prior)):
        for w, precision in (("unit", torch.ones_like(state.precision)), ("learned", state.precision)):
            analytic, cg2, converged = solve_identity(prior, y, precision)
            for method, wave in (("analytic", analytic), ("cg2", cg2), ("converged", converged)):
                waves[f"{key}_{w}_{method}"] = wave
            prefix = f"{key}_{w}"
            stats[prefix + "/cg2_analytic_max_abs"] = (analytic - cg2).abs().amax(-1)
            stats[prefix + "/converged_analytic_max_abs"] = (analytic - converged).abs().amax(-1)
            stats[prefix + "/retained_error_rms"] = power(converged - y).sqrt() / rms(prior - y)
    for mode in (f"raw_{w}_{method}" for w in ("unit", "learned") for method in ("cg2", "analytic", "converged")):
        torch.testing.assert_close(waves[mode] * scale, raw, atol=3e-6, rtol=3e-6)
    return {key: value * scale for key, value in waves.items()}, stats


def direction_metrics(y, q, s, g, band_basis):
    direction, target = q - y, s - y
    target_power, candidate_power = power(target), power(direction)
    dot = (target.conj() * direction).real.mean(-1, keepdim=True)
    keep = (target_power.sqrt() / rms(y)).flatten() >= .05
    alpha = dot / target_power.clamp_min(1e-10)
    cosine = dot / (target_power * candidate_power).clamp_min(1e-12).sqrt()
    _, coherence, count = repeat_context(y)

    def shares(spec):
        band_power = spec.unflatten(-1, (BANDS, -1)).abs().square().sum(-1)
        return (band_power / band_power.sum(-1, keepdim=True).clamp_min(1e-12)).tolist()

    return {
        "direction_valid": keep.int(), "signed_direction_cosine": cosine[keep],
        "parallel_error_relative": (alpha - 1).abs()[keep],
        "orthogonal_error_relative": (power(direction - alpha * target) / target_power.clamp_min(1e-10)).sqrt()[keep],
        "repeat_pairs": count * 4, "coherence_nonzero": (coherence > 0).int(),
        "signal_band_energy_share": shares(torch.fft.fft(s, norm="ortho")),
        "edit_band_energy_share": shares(band_basis),
        "learned_band_gain": g.tolist(),
    }


def intervention_readouts(model, raw, s, canonical, exact_action, inverse_raw, inverse_s):
    scale = rms(raw)
    y, target = raw / scale, s / scale
    state = model.observation(y)
    prior = model.stages(y, state)[-1].prior
    g_old = reference_gain(state.basis, target - state.q, GAIN_LIMITS[1])
    g_withdraw = reference_gain(state.basis, target - state.q, 1.)
    waves = dict(raw=y, q=state.q, learned_s=state.signal, old_gain_opt=render_gain(state.q, state.basis, g_old),
                 withdraw_gain_opt=render_gain(state.q, state.basis, g_withdraw), exact_s=target,
                 inverse_raw=inverse_raw / scale, inverse_s=inverse_s / scale)
    stages = {}
    for name, estimate, op in zip(AXES, (state.signal, target, state.signal, target),
                                 (state.action, state.action, exact_action, exact_action), strict=True):
        waves["last_" + name] = proximal(prior, estimate, op, SOLVE_STRENGTH, 2, state.precision)
        stages[name] = model.stages(y, state._replace(signal=estimate, action=op))
    for name, (first, _) in stages.items():
        waves[f"full_{name}_x1"] = first.waveform
    for name, (_, final) in stages.items():
        waves[f"full_{name}_x2"] = final.waveform
    output = {key: value * scale for key, value in waves.items()}
    output.update(raw=raw, exact_s=s, inverse_raw=inverse_raw, inverse_s=inverse_s)
    values = wave_metrics(output, raw, canonical)
    values.update(direction_metrics(y, state.q, target, state.gain, state.basis))
    for key in ("q", "learned_s", "old_gain_opt", "withdraw_gain_opt"):
        values[key + "/signal_nmse"] = normalized_error(output[key], s)
    return output, values


def corrected_delay(wave, shift=24):
    """Use only the retained aperture. Its missing last shift samples use zero fill."""
    return F.pad(wave[..., shift:], (0, shift))


def timing(model, clean, ids, rx, rf, policy, side, classify):
    captured, canonical = [], []
    for packet, key, receiver in zip(clean, ids, rx, strict=True):
        views = [simulate_packet(packet, key, receiver, "practical_low_urban", retained, *rf, policy, split="V-delay")
                 for retained in (False, True)]
        raw, _, y, s, _ = views[0]
        _, _, delayed_y, delayed_s, _ = views[1]
        np.testing.assert_allclose(y[0, :-24], delayed_y[0, 24:], atol=2e-6, rtol=2e-6)
        np.testing.assert_allclose(s[:-24], delayed_s[24:], atol=2e-6, rtol=2e-6)
        canonical.append(raw)
        captured.append((delayed_y[0], y[0], delayed_s, s))
    native = lambda waves: source.shared.source_iq_tensor(np.asarray(waves, dtype=np.complex64), "cuda")
    x, views = native(canonical), native(captured)
    decisions, values = [], {}
    for batch, ground in zip(views.split(source.PREDICTION_BATCH[side]), x.split(source.PREDICTION_BATCH[side]), strict=True):
        retained, compensated, retained_s, compensated_s = batch.unbind(1)
        corrected_raw, corrected_s = corrected_delay(retained), corrected_delay(retained_s)
        waves = (retained, compensated, corrected_raw, retained_s, compensated_s, corrected_s,
                 model(retained), model(corrected_raw))
        decisions.append([classify(wave) for wave in waves])
        center = slice(ground.shape[-1] // 8, -ground.shape[-1] // 8)
        edges = torch.cat((ground[:, :center.start], ground[:, center.stop:]), -1)
        for name, wave in zip(TIMING_MODES, waves, strict=True):
            region = torch.cat((wave[:, :center.start], wave[:, center.stop:]), -1)
            append_metrics(values, {name + "/center_nmse": normalized_error(wave[:, center], ground[:, center]),
                                    name + "/edge_nmse": normalized_error(region, edges),
                                    name + "/common_support_nmse": normalized_error(wave[:, :-24], ground[:, :-24])})
    return np.concatenate(decisions, axis=-1).astype(np.int16), {k: quantiles(v) for k, v in values.items()}


@torch.no_grad()
def predict(runtime, side):
    rt, project, root = spec(runtime)
    source.simulator(rt)
    shared = source.shared
    shared.prior.base.numerical_policy()
    old, parent = fitted_origin(project)
    models = {name: source.load_model(parent, side, name) for name in ARMS}
    shared.source_access(rt, project, side)
    reader = shared.route.joint.source_teacher(rt, side, differentiable=False)
    classes = shared.prior.lag.parent.gain.validation.CLASSES_PER_SIDE[side]

    def classify(wave):
        logits = reader(wave)
        if logits.shape != (len(wave), classes) or not bool(logits.isfinite().all()):
            raise FloatingPointError("Invalid frozen source F logits")
        return logits.argmax(-1).tolist()

    _, pair_proof, pair_cache = source.pairs(project, side)
    smoke = pair_cache["clean"][:2].cuda()
    for wave in identity_readouts(models, smoke)[0].values():
        classify(wave)
    del pair_cache
    print("REAL_CHECKPOINT_NO_QUERY_SMOKE_PASS", side, flush=True)

    old_proof, frozen = source.frozen(old, side)
    ids, rx, day, _, _ = source.source_panel(project, side)
    if any(not np.array_equal(new, frozen[k]) for k, new in (("ids", ids), ("rx", rx), ("day", day))):
        raise ValueError("Previous source run has a different physical packet order")
    subset = exact.panel(rx)
    history = exact.frozen_action_parent(project, side, ids[subset], rx[subset], day[subset])
    clean, renderer = exact.replay.replay_inputs(project, side, ids[subset], rx[subset], day[subset], with_action=True)
    all_ids, *_ = shared.prior.previous.combined_controls(project, side)
    rows = np.flatnonzero(np.isin(all_ids, ids))
    if not np.array_equal(all_ids[rows], ids):
        raise ValueError("Blind waveform and frozen source physical IDs differ")
    full_indices, subset_indices = [tensor(value.astype(np.int64, copy=False)) for value in (rows, subset)]
    contract = shared.overlap.v_contract(rt, side, all_ids)
    cache = project / "runs" / shared.overlap.RUN / side / "source-v-branches"
    batch_size = source.PREDICTION_BATCH[side]
    all_metrics, all_axes, identity = {}, [], None
    history_cols = [exact.MODES.index(name) for name in ("raw", "noiseless_observation", "inverse_raw", "inverse_noiseless")]
    for j, scene in enumerate(VIEWS):
        frame = shared.overlap.load_scene(cache / (scene + ".pt"), contract, scene, "cpu")
        all_raw = frame.received.index_select(0, full_indices)
        if scene == "clean":
            chunks, values = [], {}
            for raw in all_raw.split(batch_size):
                raw = raw.cuda()
                outputs, summary = identity_readouts(models, raw)
                chunks.append([classify(outputs[name]) for name in IDENTITY_MODES])
                append_metrics(values, summary)
                append_metrics(values, wave_metrics(outputs, raw, raw))
            identity = np.concatenate(chunks, axis=-1).astype(np.int16)
            if not np.array_equal(identity[0], frozen["decisions"][j, 0]):
                raise ValueError("Clean raw decisions differ from original matched prediction")
            for w in ("unit", "learned"):
                for solve in ("analytic", "cg2", "converged"):
                    if not np.array_equal(identity[IDENTITY_MODES.index(f"raw_{w}_{solve}")], identity[0]):
                        raise ValueError("Clean identity solver changed a raw decision")
            all_metrics["identity"] = {key: quantiles(value) for key, value in values.items()}
        observations = all_raw.index_select(0, subset_indices)
        chunks, values = [], {}
        for start in range(0, len(subset), batch_size):
            stop = min(start + batch_size, len(subset))
            received = observations[start:stop]
            received_np = np.asarray(received.tolist(), dtype=np.complex64)
            traces = [renderer(i, scene) if scene != "clean" else None for i in range(start, stop)]
            probes = [exact.probe_packet(packet, raw, scene, lambda trace=trace: trace)
                      for packet, raw, trace in zip(clean[start:stop], received_np, traces, strict=True)]
            signals, actions, inv_y, inv_s, errors, _ = zip(*probes, strict=True)
            if scene == "clean":
                canonical = clean[start:stop]
            else:
                # LoRa replay supplies simulator-normalized ground coordinates.
                canonical = [trace[2] for trace in traces]
            packs = [shared.source_iq_tensor(np.asarray(values, dtype=np.complex64), "cuda")
                     for values in (signals, canonical, inv_y, inv_s)]
            s, x, iy, isc = packs
            outputs, metrics = intervention_readouts(models["one_way"], received.cuda(), s, x, oracle_batch(actions), iy, isc)
            if scene == "clean":
                torch.testing.assert_close(outputs["withdraw_gain_opt"], outputs["raw"], atol=3e-6, rtol=3e-6)
            chunks.append([classify(outputs[name]) for name in AXIS_MODES])
            append_metrics(values, metrics)
            append_metrics(values, {"exact_action_relative_error": errors})
        decisions = np.concatenate(chunks, axis=-1).astype(np.int16)
        verify_cols = [AXIS_MODES.index(name) for name in ("raw", "exact_s", "inverse_raw", "inverse_s")]
        if not np.array_equal(decisions[verify_cols], history[j, history_cols]):
            raise ValueError("Independent LSMR or raw/noiseless decisions differ from exact R101 history")
        ref_cols = [old_proof["diagnostic_modes"].index(name) for name in source.DIAG[3:]]
        last_cols = [AXIS_MODES.index("last_" + name) for name in AXES]
        if not np.array_equal(decisions[last_cols], frozen["diagnostics"][j, ref_cols]):
            raise ValueError("Last-stage interventions differ from frozen r03")
        if scene == "clean" and not np.array_equal(decisions[AXIS_MODES.index("withdraw_gain_opt")], decisions[0]):
            raise ValueError("Full withdrawal did not retain clean predictions")
        all_axes.append(decisions)
        all_metrics[scene] = {key: quantiles(value) for key, value in values.items()}
        print("SOURCE_AXES_PREDICTED", side, scene, len(subset), flush=True)
    time_modes, time_metrics = timing(models["one_way"], clean, ids[subset], rx[subset], shared.NATIVE_RF_HZ[side],
                                      pair_proof["sampling"], side, classify)
    folder = root / side
    with (folder / "predictions.npz").open("xb") as stream:
        np.savez(stream, ids=ids, rx=rx, day=day, subset=subset, identity=identity,
                 axes=np.stack(all_axes), timing=time_modes)
    write(folder / "prediction.json", dict(status="PREDICTIONS_FROZEN", code_commit=rt["code_commit"],
          fit_commit=parent["code_commit"], source_truth_reads=0, target_reads=0, r101_exact_reproduction=True,
          r03_exact_reproduction=True, identity_modes=list(IDENTITY_MODES), axes_modes=list(AXIS_MODES),
          timing_modes=list(TIMING_MODES), waveform=all_metrics, timing=time_metrics))


def frozen(rt, root, side):
    folder = root / side
    proof = read(folder / "prediction.json")
    expected = dict(status="PREDICTIONS_FROZEN", code_commit=rt["code_commit"], fit_commit=source.FIT_COMMIT,
                    source_truth_reads=0, target_reads=0, r101_exact_reproduction=True, r03_exact_reproduction=True,
                    identity_modes=list(IDENTITY_MODES), axes_modes=list(AXIS_MODES), timing_modes=list(TIMING_MODES))
    if any(proof.get(key) != value for key, value in expected.items()):
        raise ValueError("Source diagnostic predictions are not frozen against the proper controls")
    with np.load(folder / "predictions.npz", allow_pickle=False) as saved:
        arrays = {key: saved[key] for key in saved.files}
    if (arrays["identity"].shape != (len(IDENTITY_MODES), 600)
            or arrays["axes"].shape != (len(VIEWS), len(AXIS_MODES), exact.COUNT)
            or arrays["timing"].shape != (len(TIMING_MODES), exact.COUNT)
            or not np.array_equal(arrays["subset"], exact.panel(arrays["rx"]))):
        raise ValueError("Source diagnostic prediction coverage differs")
    return proof, arrays


def compare(decisions, modes, truth, draws, *, baseline="raw"):
    hits = decisions == truth[None, :]
    base = hits[modes.index(baseline)]
    classes = int(truth.max()) + 1
    return {mode: dict(correct=int(ok.sum()), predicted_class_counts=np.bincount(col, minlength=classes).tolist(),
                       vs_base=source.paired(ok, base, draws))
            for mode, ok, col in zip(modes, hits, decisions, strict=True)}


def score(runtime):
    from .unified_inherited_v_truth import source_truth

    rt, project, root = spec(runtime)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or read(root / "state.json")["status"] != "PREDICTIONS_FROZEN":
        raise ValueError("Both sources must freeze predictions before separate CPU scoring")
    artifacts = {side: frozen(rt, root, side) for side in source.shared.WIDTH}
    for side, (proof, data) in artifacts.items():
        ids, rx, day, _, cfg = source.source_panel(project, side)
        if any(not np.array_equal(data[k], v) for k, v in (("ids", ids), ("rx", rx), ("day", day))):
            raise ValueError("Source truth identities are different from registered input")
        truth, subset = source_truth(project, side, ids, rx), data["subset"]
        draws = source.bootstrap(rx, cfg["source_screen"])
        small_draws = source.bootstrap(rx[subset], cfg["source_screen"])
        axes, contrasts = {}, {}
        for scene, decisions in zip(VIEWS, data["axes"], strict=True):
            axes[scene] = compare(decisions, AXIS_MODES, truth[subset], small_draws)
            hits = dict(zip(AXIS_MODES, decisions == truth[subset], strict=True))
            contrasts[scene] = {f"{a}_vs_{b}": source.paired(hits[a], hits[b], small_draws) for a, b in (
                ("withdraw_gain_opt", "old_gain_opt"), ("withdraw_gain_opt", "learned_s"),
                ("exact_s", "withdraw_gain_opt"), ("full_exact_both_x2", "last_exact_both"),
                ("full_exact_both_x2", "exact_s"), ("inverse_s", "full_exact_both_x2"))}
        write(root / side / "source-scores.json", dict(status="SOURCE_SCORED", truth_last=True, target_reads=0,
              identity=compare(data["identity"], IDENTITY_MODES, truth, draws), axes=axes, contrasts=contrasts,
              timing=compare(data["timing"], TIMING_MODES, truth[subset], small_draws, baseline="retained_raw"),
              waveform=proof["waveform"], timing_waveform=proof["timing"]))
        print("SOURCE_SCORED", side, flush=True)


def child(rt, root, runtime, action, *, side=None, gpu=None):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="" if gpu is None else str(gpu),
               OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="2")
    args = [rt["python"], "-u", "-m", MODULE, action, str(runtime)]
    out = root
    if side is not None:
        args.append(side)
        out /= side
    with (out / (action + ".log")).open("x", encoding="utf-8") as log:
        proc = subprocess.Popen(args, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        print("WORKER", action, side, proc.pid, gpu, flush=True)
        if proc.wait():
            raise RuntimeError(f"{action}/{side} failed: {log.name}")


def dispatch(runtime):
    rt, project, root = spec(runtime)
    fitted_origin(project)
    cards = rt["gpus"]
    free = source.shared.free_memory()
    if (set(cards) != set(source.shared.WIDTH) or len(set(cards.values())) != 2
            or any(free.get(gpu, 0) < source.MIN_FREE_MIB[side] for side, gpu in cards.items())):
        raise ValueError("Each side needs its own registered GPU capacity")
    root.mkdir()
    for side in cards:
        (root / side).mkdir()
    state = root / "state.json"
    source.atomic(state, dict(status="RUNNING", target_reads=0, gpus=cards))
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs = [pool.submit(child, rt, root, runtime, "predict", side=side, gpu=gpu) for side, gpu in cards.items()]
            for job in jobs:
                job.result()
        for side in cards:
            frozen(rt, root, side)
        source.atomic(state, dict(status="PREDICTIONS_FROZEN", target_reads=0))
        child(rt, root, runtime, "score")
        decided = [read(root / side / "source-scores.json") for side in cards]
        if not all(row["status"] == "SOURCE_SCORED" and row["truth_last"] and row["target_reads"] == 0 for row in decided):
            raise ValueError("Independent source scoring did not close both sides")
        source.atomic(state, dict(status="SOURCE_SCORED", truth_last=True, target_reads=0, r101_exact_reproduction=True,
                                  clean_identity_verified=True))
    except (ValueError, OSError, RuntimeError) as error:
        source.atomic(state, dict(status="TECHNICAL_FAILURE", target_reads=0, reason=str(error)))
        raise


def publish(repo, output, context, ssh_config):
    from .publish import release, release_commit

    data = read(context)
    rt = {key: data[key] for key in ("project", "frozen_sources", "python", "gpus")}
    project = PurePosixPath(rt["project"])
    releases, runs = project / "releases", project / "runs"
    rt.update(run_id=RUN, runner=MODULE, code_commit=release_commit(repo), run_root=str(runs / RUN),
              release_root=str(releases / (RUN + "-release")), external_releases=list(map(str, (
                  runs / source.RUN, runs / source.RECOVERY_RUN, runs / exact.RUN, releases / (exact.RUN + "-release")))))
    release(repo, output, rt, ssh_config, archive_extras=("tools/r17_activation_factorization.py",))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    for name in ("dispatch", "predict", "score", "publish"):
        entry = actions.add_parser(name)
        if name == "publish":
            for key in ("repo", "output", "context", "ssh-config"):
                entry.add_argument("--" + key, type=Path, required=True)
        else:
            entry.add_argument("runtime", type=Path)
            if name == "predict":
                entry.add_argument("side", choices=tuple(source.shared.WIDTH))
    values = vars(parser.parse_args())
    action = values.pop("action")
    dict(dispatch=dispatch, predict=predict, score=score, publish=publish)[action](**values)


if __name__ == "__main__":
    main()
