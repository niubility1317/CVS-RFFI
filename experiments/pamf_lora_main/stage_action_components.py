"""Isolate components of the exact late solve action at fixed source disturbance."""

import numpy as np
import torch

from .observation_gain import rms
from .observation_gain_action_components import oracle_batch, prepare_batch as prepare_propagation
from .observation_gain_train import applied_measurement_correction
from .physical_inverse import ReplayAction


COMPONENT_MODES = (
    "exact_second", "second_stationary_propagation", "second_without_image",
    "second_static_main_phase", "second_static_main_gain",
)
MODES = ("raw", "learned", "off", "exact_noise", *COMPONENT_MODES)
CONTRASTS = (
    ("learned", "strongest"), ("exact_noise", "learned"),
    ("exact_second", "exact_noise"), ("exact_second", "strongest"),
    *((mode, "exact_second") for mode in COMPONENT_MODES[1:]),
    *((mode, "exact_noise") for mode in COMPONENT_MODES[1:]),
)


def main_controls(exact):
    phase, gain = [], []
    for action in exact.actions:
        amplitude = np.abs(action.main)
        angle = np.angle(action.main)
        fixed_phase = amplitude * np.exp(1j * angle[len(angle) // 2])
        fixed_gain = np.sqrt(np.mean(amplitude ** 2)) * np.exp(1j * angle)
        phase.append(ReplayAction(action.propagation, fixed_phase, action.image))
        gain.append(ReplayAction(action.propagation, fixed_gain, action.image))
    return oracle_batch(phase), oracle_batch(gain)


def prepare_batch(clean, received, scene, render, device):
    noiseless, _, (stationary, no_image, exact) = prepare_propagation(clean, received, scene, render, device)
    return noiseless, (exact, stationary, no_image, *main_controls(exact)), None


def readouts(model, raw, noiseless, components):
    cfg = model.config
    if (cfg.get("physical_inverse_ridge") != .15 or cfg["cg_steps"] != 12
            or cfg.get("post_correction_precision") or cfg.get("refine_receive_action")
            or cfg.get("second_stage_measurement") != "carried"):
        raise ValueError("Expected the frozen R180 two-stage physical inverse")
    full = components[0]
    measured_noise = (raw - noiseless, torch.zeros_like(raw))
    learned = model(raw)
    off = model._restore(raw, solve_gain_mode="off").restored
    reference = model._restore(raw, known_noise=measured_noise, capture=True)
    rows = [raw, learned, off, reference.restored]
    scale = rms(raw).flatten()

    def relative_rms(error):
        return error.abs().square().mean(-1).sqrt() / scale

    first = reference.stages[0].trajectory[2]
    first_state_delta = torch.zeros_like(scale)
    measurement_error = torch.zeros_like(scale)
    diagnostics = {}
    for mode, action in zip(COMPONENT_MODES, components, strict=True):
        result = model._restore(raw, known_noise=measured_noise, known_solve_action=(None, action), capture=True)
        end = result.stages[1]
        state_error = (result.stages[0].trajectory[2] - first).abs().amax(-1)
        first_state_delta = torch.maximum(first_state_delta, state_error)
        used = raw - applied_measurement_correction(end)
        measurement_error = torch.maximum(measurement_error, relative_rms(used - noiseless))
        diagnostics[f"{mode}_true_forward_error_ratio"] = relative_rms(
            full.apply(end.trajectory[2]) - noiseless).tolist()
        rows.append(result.restored)
    if torch.any(first_state_delta != 0):
        raise RuntimeError("Late solve controls must preserve the exact same first-stage result")
    diagnostics.update(first_state_delta_max=first_state_delta.tolist(),
                       second_measurement_error_ratio=measurement_error.tolist())
    return rows, diagnostics
