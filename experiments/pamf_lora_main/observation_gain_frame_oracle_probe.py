"""Held-out source-U noise/action counterfactual for frozen output-frame models."""

import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from experiments.pamf_lora_main import observation_gain_clean_source as protocol
from experiments.pamf_lora_main.observation_gain import load_observation_restorer, rms
from experiments.pamf_lora_main.observation_gain_source import OracleBatch
from experiments.pamf_lora_main.observation_gain_train import simulate_packet
from experiments.pamf_lora_main.shared_iq_restorer import periodic_innovation


def band_projection_error(noise, predicted, proposal):
    """Diagnostic lower bound for real per-band correction coefficients."""
    shape = (noise.shape[0], 8, noise.shape[-1] // 8)
    def bands(value):
        return torch.fft.fftshift(torch.fft.fft(value, norm="ortho"), dim=-1).reshape(shape)
    target, residual, direction = bands(noise), bands(noise - predicted), bands(proposal)
    coefficient = (direction.conj() * residual).real.mean(-1, keepdim=True) / (
        direction.abs().square().mean(-1, keepdim=True).clamp_min(1e-12))
    return ((residual - coefficient * direction).abs().square().mean(-1) /
            target.abs().square().mean(-1).clamp_min(1e-12))


@torch.no_grad()
def diagnose(runtime, side, direction=False, relative=False, repeat_run=False, spectral=False, global_run=False, phase_supervised=False):
    rt, project, root, cfg = protocol.spec(runtime)
    expected_run = (protocol.PHASE_SUPERVISION_RUN if phase_supervised else protocol.GLOBAL_PHASE_RUN if global_run else protocol.SPECTRAL_REPEAT_RUN if spectral else protocol.REPEAT_DIRECTION_RUN if repeat_run else protocol.RELATIVE_NOISE_RUN if relative else
                    protocol.FRAME_DIRECTION_RUN if direction else protocol.CLEAN_FRAME_RUN)
    if rt["run_id"] != expected_run or protocol.read(root / "state.json")["status"] != "SOURCE_SCORED":
        raise ValueError("Expected frozen clean-frame source experiment")
    protocol.verify_weights(root, side, rt, cfg)
    release_code = (Path(rt["release_root"]) / "code").resolve()
    sys.path.insert(0, str(release_code))
    from leo_practical import channel
    if Path(channel.__file__).resolve().parents[1] != release_code:
        raise ValueError("Expected the registered source simulator")
    shared = protocol.shared
    shared.prior.base.numerical_policy()
    source, ids, _ = shared.source_access(rt, project, side)
    reader = shared.route.joint.source_teacher(rt, side, differentiable=False)
    with np.load(project / "runs" / protocol.FIT_REF / side / "source-selection.npz", allow_pickle=False) as selected:
        held, fitted, receivers = (selected[key] for key in ("oracle_ids", "fit_ids", "oracle_rx"))
    if len(held) != 60 or not np.isin(held, ids).all() or np.intersect1d(held, fitted).size:
        raise ValueError("Expected disjoint source-U packets")
    packets = protocol.original.packets(source, held, side)
    names = (("phase05", "phase20") if phase_supervised else ("global_aligned", "global_raw") if global_run else ("spectral1", "spectral4") if spectral else ("repeat35", "repeat100") if repeat_run else ("rel025", "rel100") if relative else
             ("dir05", "dir20") if direction else ("frame64", "frame256"))
    paths = {name: root / side / name / "model.pt" for name in names}
    parent_run, parent_name = ((protocol.GLOBAL_PHASE_RUN, "global_raw") if phase_supervised else
                               (protocol.RELATIVE_NOISE_RUN, "rel025") if repeat_run or spectral or global_run else
                               (protocol.FRAME_DIRECTION_RUN, "dir05") if relative else
                               (protocol.CLEAN_FRAME_RUN, "frame256") if direction
                               else (protocol.FRAME_RUN, "frame16"))
    paths["parent"] = project / "runs" / parent_run / side / parent_name / "model.pt"
    models = {name: load_observation_restorer(path, "cuda") for name, path in paths.items()}
    result = {}
    for scene in ("practical_low_suburban", "practical_low_urban"):
        flags = {name: {mode: [] for mode in ("raw", "learned", "gain_off", "known_noise", "known_action", "both", "stage0_reuse", "oracle_scale", "repeat_off", "consistent_action", "consistent_both", "estimated_action_frame", "true_action_frame", "consistent_action_frame", "consistent_both_action_frame", "aligned_reference", "noise_free_signal", "known_global_phase")}
                 for name in models}
        cosines = {name: [] for name in models}
        ratios = {name: [] for name in models}
        scales = {name: [] for name in models}
        band_errors = {name: [] for name in models}
        projected_errors = {name: {direction: [] for direction in ("repeat", "innovation")}
                            for name in models}
        gate_sizes = {name: [] for name in models}
        repeat_sizes = {name: [] for name in models}
        global_errors = {name: [] for name in models}
        global_values = {name: [] for name in models}
        gauge_angles = []
        for start in range(0, len(held), shared.MICRO[side]):
            stop = start + shared.MICRO[side]
            samples = [simulate_packet(packet, row, rx, scene, pos % 2 == 1,
                                       *shared.NATIVE_RF_HZ[side], cfg["sampling"], split="oracle", oracle=True)
                       for pos, (packet, row, rx) in enumerate(
                           zip(packets[start:stop], held[start:stop], receivers[start:stop], strict=True), start)]
            clean, aligned, observed, signal, noise, actions = zip(*samples, strict=True)
            convert = lambda values: shared.source_iq_tensor(np.stack(values), "cuda")
            clean, aligned, observed, signal, noise = (convert(values) for values in (clean, aligned, observed, signal, noise))
            gauge = torch.angle((clean.conj() * aligned).mean(-1))
            gauge_angles.extend(gauge.abs().cpu().tolist())
            raw, true_noise = observed[:, 0], noise[:, 0]
            repeat = periodic_innovation(raw / rms(raw)) * rms(raw)
            reference_decision = reader(clean).argmax(-1)
            oracle = OracleBatch(actions)
            oracle.channel = SimpleNamespace(rotation=None)
            for name, model in models.items():
                captured = []
                phase_logits = []
                estimated_actions = []
                original_action = model.receive_action
                def record_action(*args):
                    action = original_action(*args)
                    estimated_actions.append(action)
                    return action
                gate = model.stage.repeat_gate
                hook = gate.register_forward_hook(lambda module, args, output: captured.append(output)) if gate is not None else None
                phase_hook = model.phase[-1].register_forward_hook(lambda module, args, output: phase_logits.append(output))
                try:
                    with patch.object(model, "receive_action", side_effect=record_action):
                        actual = model._restore(raw, capture=True)
                finally:
                    if hook is not None:
                        hook.remove()
                    phase_hook.remove()
                if model.config.get("global_phase", False):
                    predicted_global = torch.pi * phase_logits[0][:, 2].tanh()
                    expected_global = gauge if model.config.get("raw_coordinate", False) else torch.zeros_like(gauge)
                    error = torch.angle(torch.polar(torch.ones_like(gauge), predicted_global - expected_global)).abs()
                    global_values[name].extend(predicted_global.abs().cpu().tolist())
                    global_errors[name].extend(error.cpu().tolist())
                    def override_global(module, args, output):
                        replaced = output.clone()
                        replaced[:, 2] = torch.atanh((expected_global / torch.pi).clamp(-.999999, .999999))
                        return replaced
                    phase_override = model.phase[-1].register_forward_hook(override_global)
                    try:
                        known_global_phase = model._restore(raw).restored
                    finally:
                        phase_override.remove()
                else:
                    known_global_phase = actual.restored
                model.stage.repeat_gate = None
                try:
                    repeat_off = model._restore(raw).restored
                finally:
                    model.stage.repeat_gate = gate
                if captured:
                    coefficient = model.stage.repeat_limit * captured[0].squeeze(1).tanh()
                    gate_sizes[name].extend(coefficient.abs().mean(-1).cpu().tolist())
                    repeat_sizes[name].extend((rms(coefficient * repeat) / rms(true_noise))[:, 0].cpu().tolist())
                # Replace the same action in stage residuals and solves; timing/coarse/prior remain learned.
                with patch.object(model, "receive_action", return_value=oracle):
                    consistent_action = model._restore(raw, capture=True)
                    consistent_both = model._restore(raw, known_noise=true_noise, capture=True)
                level = rms(raw)
                estimated_frame = estimated_actions[0].apply(actual.stages[-1].trajectory[2] / level) * level
                true_frame = oracle.apply(actual.stages[-1].trajectory[2] / level) * level
                action_frame = oracle.apply(consistent_action.stages[-1].trajectory[2] / level) * level
                both_frame = oracle.apply(consistent_both.stages[-1].trajectory[2] / level) * level
                predicted = actual.stages[0].noise
                alignment = (predicted.conj() * true_noise).real.mean(-1, keepdim=True)
                scale = alignment / rms(predicted).square().clamp_min(1e-12)
                waves = (raw, actual.restored, model._restore(raw, gain_mode="off").restored,
                         model._restore(raw, known_noise=true_noise).restored,
                         model._restore(raw, known_action=oracle).restored,
                         model._restore(raw, known_noise=true_noise, known_action=oracle).restored,
                         model._restore(raw, known_noise=predicted).restored,
                         model._restore(raw, known_noise=predicted * scale).restored, repeat_off,
                         consistent_action.restored, consistent_both.restored,
                         estimated_frame, true_frame, action_frame, both_frame, aligned, signal, known_global_phase)
                for mode, wave in zip(flags[name], waves, strict=True):
                    flags[name][mode].extend((reader(wave).argmax(-1) == reference_decision).cpu().tolist())
                cosine = alignment / (rms(predicted) * rms(true_noise)).clamp_min(1e-12)
                cosines[name].extend(cosine[:, 0].cpu().tolist())
                ratios[name].extend((rms(predicted) / rms(true_noise))[:, 0].cpu().tolist())
                scales[name].extend(scale[:, 0].cpu().tolist())
                spectrum = torch.fft.fftshift(torch.fft.fft(true_noise, norm="ortho"), dim=-1)
                error = torch.fft.fftshift(torch.fft.fft(predicted - true_noise, norm="ortho"), dim=-1)
                shape = (spectrum.shape[0], 8, spectrum.shape[-1] // 8)
                band_errors[name].extend((error.reshape(shape).abs().square().mean(-1) /
                                          spectrum.reshape(shape).abs().square().mean(-1).clamp_min(1e-12)).cpu().tolist())
                for direction, proposal in (("repeat", repeat), ("innovation", actual.stages[0].trajectory[0])):
                    projected_errors[name][direction].extend(band_projection_error(true_noise, predicted, proposal).cpu().tolist())
        result[scene] = {}
        for name, values in flags.items():
            raw = np.asarray(values["raw"], dtype=bool)
            result[scene][name] = {"noise_cosine_p05_p50_p95": np.quantile(cosines[name], [.05, .5, .95]).tolist(),
                "noise_rms_ratio_p05_p50_p95": np.quantile(ratios[name], [.05, .5, .95]).tolist(),
                "oracle_scale_p05_p50_p95": np.quantile(scales[name], [.05, .5, .95]).tolist(),
                "noise_band_relative_mse_p50": np.median(band_errors[name], axis=0).tolist(),
                "oracle_band_projected_mse_p50": {key: np.median(value, axis=0).tolist()
                                                   for key, value in projected_errors[name].items()},
                "repeat_coefficient_abs_mean_p50": float(np.median(gate_sizes[name])) if gate_sizes[name] else None,
                "repeat_component_to_true_noise_rms_p50": float(np.median(repeat_sizes[name])) if repeat_sizes[name] else None,
                "absolute_gauge_radians_p05_p50_p95": np.quantile(gauge_angles, [.05, .5, .95]).tolist(),
                "global_phase_abs_radians_p05_p50_p95": np.quantile(global_values[name], [.05, .5, .95]).tolist() if global_values[name] else None,
                "global_phase_gauge_error_radians_p05_p50_p95": np.quantile(global_errors[name], [.05, .5, .95]).tolist() if global_errors[name] else None,
                "readouts": {mode: dict(matched=int(np.sum(matches)),
                    vs_raw=shared.count_delta(np.asarray(matches, dtype=bool), raw),
                    vs_learned=shared.count_delta(np.asarray(matches, dtype=bool),
                                                 np.asarray(values["learned"], dtype=bool)),
                    vs_stage0_reuse=shared.count_delta(np.asarray(matches, dtype=bool),
                                                      np.asarray(values["stage0_reuse"], dtype=bool)),
                    vs_consistent_action=shared.count_delta(np.asarray(matches, dtype=bool),
                                                           np.asarray(values["consistent_action"], dtype=bool)),
                    vs_consistent_both=shared.count_delta(np.asarray(matches, dtype=bool),
                                                         np.asarray(values["consistent_both"], dtype=bool)))
                    for mode, matches in values.items()}}
    return dict(status="SOURCE_U_FRAME_ORACLE_COMPLETE", side=side, packets=len(held),
                gpu=os.environ.get("CUDA_VISIBLE_DEVICES"), source_truth_reads=0, target_reads=0,
                training_updates=0, proxy="agreement_with_clean_frozen_reader", results=result)


if __name__ == "__main__":
    mode = sys.argv[3] if len(sys.argv) > 3 else "frame"
    print(json.dumps(diagnose(Path(sys.argv[1]), sys.argv[2], direction=mode == "direction",
                              relative=mode == "relative", repeat_run=mode == "repeat",
                              spectral=mode == "spectral", global_run=mode == "global",
                              phase_supervised=mode == "phase_supervised"), allow_nan=False))
