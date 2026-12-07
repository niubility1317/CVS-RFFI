"""Use the same exact source disturbance to isolate the second-stage measurement update."""

import numpy as np

from .observation_gain import rms
from .shared_iq_restorer import periodic_innovation
from .simulator_joint_restorer import SimulatorAction, SimulatorObservation


CONDITIONS = {
    "reset_incremental": (False, True),
    "carry_incremental": (True, True),
    "reset_prior_only": (False, False),
    "carry_prior_only": (True, False),
}
MODES = ("raw", "learned", "off", "physical", "oracle_exact_first", "oracle_exact_then_learned",
         *CONDITIONS, "exact_physical")
PAIRED_ANCHORS = {"physical": "physical"}
DISTURBANCE_ANCHORS = ("oracle_exact_first", "oracle_exact_then_learned")
CONTRASTS = (
    ("reset_incremental", "oracle_exact_then_learned"),
    ("carry_incremental", "reset_incremental"),
    ("carry_prior_only", "reset_prior_only"),
    ("carry_incremental", "carry_prior_only"),
    ("reset_incremental", "reset_prior_only"),
    *((mode, "oracle_exact_first") for mode in (*CONDITIONS, "exact_physical")),
    ("carry_incremental", "strongest"), ("carry_prior_only", "strongest"),
    ("exact_physical", "strongest"), ("exact_physical", "primary_control"),
    ("exact_physical", "other_control"),
)


def interaction(hits):
    return (hits["carry_incremental"].astype(np.int8) - hits["reset_incremental"]
            - hits["carry_prior_only"] + hits["reset_prior_only"])


def readouts(model, raw, actual_noise, metadata, *, restored):
    action = SimulatorAction.pack(metadata.action.actions, raw.device)
    info = SimulatorObservation(action, metadata.expected_noise_power)
    start = restored.physical_start(raw, info)
    first = restored.solve_stage(start, start.initial, start.observed, None, injected_disturbance=actual_noise)
    reset = start.observed
    carried = reset - first.disturbance
    measurements = {False: (reset, periodic_innovation(reset)), True: (carried, periodic_innovation(carried))}
    legacy = restored.solve_stage(start, first.waveform, *measurements[False]).to_native(start.scale)
    native_first = first.to_native(start.scale)
    denoised = raw - actual_noise
    nominal_zero = info.expected_noise_power * 0.
    exact_physical = restored.physical_start(denoised, SimulatorObservation(action, nominal_zero))
    waves = [raw, model(raw), model._restore(raw, solve_gain_mode="off").restored, start.initial * start.scale,
             native_first.waveform, legacy.waveform]
    statistics = {}
    scale = rms(raw).flatten()

    def relative(wave):
        return (wave.abs().square().mean(-1).sqrt() / scale).tolist()

    for name, (carry, incremental) in CONDITIONS.items():
        final = restored.solve_stage(
            start, first.waveform, *measurements[carry],
            use_disturbance=incremental, bound_to_innovation=True).to_native(start.scale)
        waves.append(final.waveform)
        for quantity, wave in (("innovation", final.innovation), ("disturbance", final.disturbance),
                               ("gain", final.gain_edit), ("update", final.waveform - native_first.waveform),
                               ("error_at_noiseless_observation", denoised - action.apply(final.waveform))):
            statistics[f"{name}_{quantity}_rms"] = relative(wave)
    waves.append(exact_physical.initial * exact_physical.scale)
    return waves, statistics
