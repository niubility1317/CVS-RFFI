"""Separate local disturbance and real gain in one frozen stage-two observation equation."""

import numpy as np

from .observation_gain import apply_precision, power, rms


DOSES = {
    "second_no_local_edits": (0., 0.),
    "second_disturbance_only": (1., 0.),
    "second_gain_only": (0., 1.),
    "second_quarter_both": (.25, .25),
    "second_half_both": (.5, .5),
}
MODES = ("raw", "learned", "off", "stage_one", *DOSES)
CONTRASTS = (
    ("learned", "stage_one"), ("learned", "second_no_local_edits"),
    ("second_disturbance_only", "second_no_local_edits"), ("second_gain_only", "second_no_local_edits"),
    ("learned", "second_disturbance_only"), ("learned", "second_gain_only"),
    *((mode, reference) for mode in DOSES for reference in ("stage_one", "strongest")),
    *((mode, "learned") for mode in ("second_quarter_both", "second_half_both")),
    ("second_no_local_edits", "primary_control"), ("second_no_local_edits", "other_control"),
)


def interaction(hits):
    return (hits["learned"].astype(np.int8) - hits["second_disturbance_only"]
            - hits["second_gain_only"] + hits["second_no_local_edits"])


def readouts(model, iq, _unused, _reference):
    if model.config.get("second_stage_measurement") != "carried" or not model.config.get("observation_frame"):
        raise ValueError("Expected the frozen carried measurement model in observation coordinates")
    full = model._restore(iq, capture=True, capture_joint=True)
    first = full.timing.apply(full.stages[0].trajectory[2])
    second = full.stages[1]
    equation = second.equation
    scale = rms(iq)

    def backproject(subtracted):
        return -equation.weight * equation.action.adjoint(apply_precision(subtracted / scale, equation.precision))

    disturbance = backproject(second.noise)
    gain = second.joint_dose * backproject(second.innovation_edit)
    rhs = equation.prior_rhs + equation.observation_rhs
    waves = [iq, full.restored, model._restore(iq, solve_gain_mode="off").restored, first]
    stats = {
        "normal_rhs_disturbance_rms": power(disturbance).sqrt().flatten().tolist(),
        "normal_rhs_gain_rms": power(gain).sqrt().flatten().tolist(),
        "inherited_measurement_rms_ratio": (power(second.observation_offset).sqrt() / scale).flatten().tolist(),
        "second_innovation_rms_ratio": (power(second.trajectory[0]).sqrt() / scale).flatten().tolist(),
    }
    for name, (direct_fraction, gain_fraction) in DOSES.items():
        edited_rhs = rhs - (1. - direct_fraction) * disturbance - (1. - gain_fraction) * gain
        wave = full.timing.apply(equation.solve(edited_rhs) * scale)
        waves.append(wave)
        stats[f"{name}_update_rms_ratio"] = (power(wave - first).sqrt() / scale).flatten().tolist()
    return waves, stats
