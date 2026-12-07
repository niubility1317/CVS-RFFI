"""Separate the learned prior and disturbance around one simulator physical solution."""

import numpy as np
import torch

from .observation_gain import rms
from .simulator_joint_restorer import SimulatorAction, SimulatorObservation


CONDITIONS = {
    "joint": (True, True),
    "prior_only": (True, False),
    "disturbance_only": (False, True),
    "measurement_only": (False, False),
}
MODES = ("raw", "learned", "off", "physical", "joint_gain_off",
         *(f"{mode}_{stage}" for stage in ("first", "final") for mode in CONDITIONS))
PAIRED_ANCHORS = {
    "physical": "physical",
    "joint_gain_off": "gain_on_readout_off",
    "joint_first": "first_stage",
    "joint_final": "gain_on",
}
CONTRASTS = (
    ("measurement_only_first", "physical"), ("measurement_only_final", "physical"),
    ("prior_only_first", "measurement_only_first"), ("disturbance_only_first", "measurement_only_first"),
    ("joint_first", "prior_only_first"), ("joint_first", "disturbance_only_first"),
    ("prior_only_first", "physical"), ("disturbance_only_first", "physical"), ("joint_first", "physical"),
    ("joint_first", "strongest"), ("prior_only_first", "strongest"), ("disturbance_only_first", "strongest"),
    ("joint_final", "prior_only_final"), ("joint_final", "disturbance_only_final"),
    ("joint_final", "measurement_only_final"), ("joint_final", "joint_gain_off"), ("joint_final", "strongest"),
    ("prior_only_final", "prior_only_first"), ("disturbance_only_final", "disturbance_only_first"),
    ("joint_final", "joint_first"),
    ("measurement_only_final", "primary_control"), ("measurement_only_final", "other_control"),
)


def interaction(hits, stage):
    """A same-packet interaction, retaining the effect of each term by itself."""
    joint = hits[f"joint_{stage}"].astype(np.int8)
    return joint - hits[f"prior_only_{stage}"] - hits[f"disturbance_only_{stage}"] + hits[f"measurement_only_{stage}"]


def readouts(model, raw, _unused, metadata, *, restored):
    action = SimulatorAction.pack(metadata.action.actions, raw.device)
    info = SimulatorObservation(action, metadata.expected_noise_power)
    combined = {
        mode: restored.estimate(raw, info, use_prior=prior, use_disturbance=disturbance)
        for mode, (prior, disturbance) in CONDITIONS.items()
    }
    initial = combined["joint"].initial
    if any(not torch.equal(value.initial, initial) for value in combined.values()):
        raise ValueError("A learned-term control changed the physical initial state")
    gain_off = restored.estimate(raw, info, gain=False)
    values = [raw, model(raw), model._restore(raw, solve_gain_mode="off").restored, initial, gain_off.waveform]
    statistics = {}
    scale = rms(raw).flatten()

    def relative(wave):
        return (wave.abs().square().mean(-1).sqrt() / scale).tolist()

    previous = {mode: initial for mode in combined}
    for i, label in enumerate(("first", "final")):
        for mode, result in combined.items():
            stage = result.stages[i]
            values.append(stage.waveform)
            prefix = f"{mode}_{label}"
            statistics.update({
                f"{prefix}_prior_rms": relative(stage.prior),
                f"{prefix}_disturbance_rms": relative(stage.disturbance),
                f"{prefix}_gain_rms": relative(stage.gain_edit),
                f"{prefix}_actual_update_rms": relative(stage.waveform - previous[mode]),
                f"{prefix}_remaining_received_residual_rms": relative(raw - action.apply(stage.waveform)),
            })
            previous[mode] = stage.waveform
    return values, statistics
