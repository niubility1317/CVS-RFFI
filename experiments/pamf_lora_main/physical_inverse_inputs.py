"""Cross exact disturbance and the solve action in a frozen physical inverse."""

import torch

from .observation_gain import rms


MODES = ("raw", "learned", "off", "exact_noise", "exact_action", "exact_action_noise")
CONTRASTS = (
    ("learned", "raw"), ("learned", "off"), ("learned", "strongest"),
    ("exact_noise", "learned"), ("exact_action", "learned"),
    ("exact_action_noise", "exact_noise"), ("exact_action_noise", "exact_action"),
    ("exact_action_noise", "strongest"), ("exact_action_noise", "primary_control"),
    ("exact_action_noise", "other_control"),
)


def readouts(model, raw, noiseless, oracle):
    cfg = model.config
    if (cfg.get("physical_inverse_ridge") != .05 or cfg.get("post_correction_precision")
            or cfg.get("cg_steps") != 12 or cfg.get("second_stage_measurement") != "carried"):
        raise ValueError("Expected the frozen R172 0.05 physical inverse with carried observations")
    # The first corrected observation is carried. No realized disturbance remains to subtract again.
    exact = raw - noiseless
    exact_at_each_stage = (exact, torch.zeros_like(exact))
    learned = model._restore(raw, capture=True, capture_joint=True)
    rows = (
        learned,
        model._restore(raw, capture=True, solve_gain_mode="off"),
        model._restore(raw, capture=True, known_noise=exact_at_each_stage),
        model._restore(raw, capture=True, known_solve_action=oracle),
        model._restore(raw, capture=True, known_solve_action=oracle, known_noise=exact_at_each_stage),
    )
    scale = rms(raw).flatten()

    def relative_rms(wave):
        return (wave.abs().square().mean(-1).sqrt() / scale).tolist()

    def applied_noise(stage):
        if stage.innovation_edit is None:
            return stage.noise
        return stage.noise + stage.joint_dose * stage.innovation_edit

    fitted_action = learned.stages[0].equation.action
    metrics = {"learned_operator_error_ratio": relative_rms(
        fitted_action.apply(learned.coarse) - oracle.apply(learned.coarse))}
    for mode, row in zip(MODES[1:], rows, strict=True):
        for i, (stage, baseline) in enumerate(zip(row.stages, learned.stages, strict=True), 1):
            observation = raw if stage.observation_offset is None else raw - stage.observation_offset
            removed = applied_noise(stage)
            corrected = observation - removed
            incoming, prior, solved = stage.trajectory
            prefix = f"{mode}_stage{i}"
            metrics[f"{prefix}_remaining_noise_ratio"] = relative_rms(corrected - noiseless)
            metrics[f"{prefix}_noise_change_ratio"] = relative_rms(removed - applied_noise(baseline))
            metrics[f"{prefix}_dose_change"] = (stage.joint_dose - baseline.joint_dose).abs().flatten().tolist()
            metrics[f"{prefix}_update_ratio"] = relative_rms(solved - prior)
            metrics[f"{prefix}_trajectory_change_ratio"] = relative_rms(solved - baseline.trajectory[2])
            metrics[f"{prefix}_incoming_change_ratio"] = relative_rms(incoming - baseline.trajectory[0])
            metrics[f"{prefix}_noiseless_projection_error_ratio"] = relative_rms(oracle.apply(solved) - noiseless)
    return [raw, *(row.restored for row in rows)], metrics
