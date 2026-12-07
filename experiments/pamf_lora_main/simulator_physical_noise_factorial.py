"""Separate known additive disturbance and nominal precision in one physical inverse."""

import numpy as np

from .observation_gain import rms
from .simulator_joint_restorer import RIDGE_FLOOR, SimulatorAction, SimulatorObservation


CONDITIONS = {
    "physical": (False, False),
    "raw_zero_nominal": (False, True),
    "denoised_nominal": (True, False),
    "exact_physical": (True, True),
}
MODES = ("raw", "learned", "off", *CONDITIONS)
PAIRED_ANCHORS = {"physical": "physical"}
CONTRASTS = (
    ("denoised_nominal", "physical"), ("exact_physical", "raw_zero_nominal"),
    ("raw_zero_nominal", "physical"), ("exact_physical", "denoised_nominal"),
    *((mode, baseline) for mode in CONDITIONS for baseline in ("raw", "strongest")),
    ("exact_physical", "primary_control"), ("exact_physical", "other_control"),
)


def interaction(hits):
    return (hits["exact_physical"].astype(np.int8) - hits["denoised_nominal"]
            - hits["raw_zero_nominal"] + hits["physical"])


def readouts(model, raw, actual_noise, metadata, *, restored):
    action = SimulatorAction.pack(metadata.action.actions, raw.device)
    nominal = metadata.expected_noise_power
    denoised = raw - actual_noise
    scale = rms(raw).flatten()
    waves = [raw, model(raw), model._restore(raw, solve_gain_mode="off").restored]
    metrics = {}
    for name, (subtract, zero_nominal) in CONDITIONS.items():
        observation = denoised if subtract else raw
        info = SimulatorObservation(action, nominal * 0. if zero_nominal else nominal)
        start = restored.physical_start(observation, info)
        wave = start.initial * start.scale
        waves.append(wave)
        metrics[f"{name}_ridge"] = start.precision.reciprocal().flatten().tolist()
        metrics[f"{name}_anchor_weight"] = (RIDGE_FLOOR * start.precision).flatten().tolist()
        error = denoised - action.apply(wave)
        metrics[f"{name}_noiseless_observation_error_ratio"] = (error.abs().square().mean(-1).sqrt() / scale).tolist()
    return waves, metrics
