"""Separate first- and second-stage solve actions on the frozen R180 source panel."""

import torch

from .observation_gain import rms
from .observation_gain_train import applied_measurement_correction


MODES = ("raw", "learned", "off", "learned_first", "learned_second", "learned_both",
         "exact_noise", "exact_first", "exact_second", "exact_both")
CONTRASTS = (
    ("learned", "strongest"), ("exact_noise", "learned"),
    ("learned_first", "learned"), ("learned_second", "learned"), ("learned_both", "learned"),
    ("exact_first", "exact_noise"), ("exact_second", "exact_noise"), ("exact_both", "exact_noise"),
    ("exact_both", "exact_first"), ("exact_both", "exact_second"),
    ("exact_both", "learned_both"), ("exact_both", "strongest"),
    ("exact_both", "primary_control"), ("exact_both", "other_control"),
)
CELL_NAMES = {
    "modeled_disturbance": ("learned", "learned_first", "learned_second", "learned_both"),
    "known_disturbance": ("exact_noise", "exact_first", "exact_second", "exact_both"),
}


def readouts(model, raw, noiseless, oracle):
    cfg = model.config
    if (cfg.get("physical_inverse_ridge") != .15 or cfg.get("post_correction_precision")
            or cfg.get("refine_receive_action") or cfg.get("cg_steps") != 12
            or cfg.get("second_stage_measurement") != "carried"):
        raise ValueError("Expected the R180 fixed physical inverse")
    exact_noise = (raw - noiseless, torch.zeros_like(raw))
    rows = {"off": model._restore(raw, capture=True, solve_gain_mode="off")}
    overrides = ((None, None), (oracle, None), (None, oracle), (oracle, oracle))
    for names, noise in ((CELL_NAMES["modeled_disturbance"], None),
                         (CELL_NAMES["known_disturbance"], exact_noise)):
        for mode, actions in zip(names, overrides, strict=True):
            rows[mode] = model._restore(raw, capture=True, known_noise=noise, known_solve_action=actions)

    scale = rms(raw).flatten()

    def relative_rms(wave):
        return (wave.abs().square().mean(-1).sqrt() / scale).tolist()

    metrics = {}
    for mode in MODES[1:]:
        for idx, stage in enumerate(rows[mode].stages, 1):
            actual_measurement = raw - applied_measurement_correction(stage)
            state = stage.trajectory[2]
            prefix = f"{mode}_stage{idx}"
            metrics[f"{prefix}_measurement_error_ratio"] = relative_rms(actual_measurement - noiseless)
            metrics[f"{prefix}_physical_consistency_error_ratio"] = relative_rms(oracle.apply(state) - noiseless)
            metrics[f"{prefix}_state_change_ratio"] = relative_rms(
                state - rows["learned"].stages[idx - 1].trajectory[2])
    return [raw, *(rows[mode].restored for mode in MODES[1:])], metrics
