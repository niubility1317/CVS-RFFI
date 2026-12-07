"""Test the first-stage noise direction with known source simulation at equal RMS."""

import torch

from .observation_gain import rms
from .simulator_joint_restorer import SimulatorAction, SimulatorObservation


MODES = ("raw", "learned", "off", "physical", "joint_gain_off",
         "joint_first", "joint_final", "prior_only_first", "prior_only_first_then_learned",
         "oracle_direction_first", "oracle_direction_then_learned",
         "oracle_dose_first", "oracle_exact_first", "oracle_exact_then_learned")
PAIRED_ANCHORS = {
    "physical": "physical",
    "joint_gain_off": "gain_on_readout_off",
    "joint_first": "first_stage",
    "joint_final": "gain_on",
}
CONTRASTS = (
    ("joint_first", "physical"), ("prior_only_first", "physical"),
    ("oracle_direction_first", "joint_first"), ("oracle_direction_first", "prior_only_first"),
    ("oracle_dose_first", "joint_first"), ("oracle_exact_first", "oracle_direction_first"),
    ("oracle_exact_first", "physical"), ("oracle_exact_first", "prior_only_first"),
    ("oracle_direction_then_learned", "joint_final"), ("oracle_exact_then_learned", "joint_final"),
    ("oracle_exact_then_learned", "oracle_exact_first"),
    ("oracle_direction_first", "strongest"), ("oracle_exact_first", "strongest"),
    ("oracle_exact_first", "primary_control"), ("oracle_exact_first", "other_control"),
)


def at_rms(direction, reference, available_scale):
    """Use a phase-preserving normalized direction only if it is defined."""
    size = torch.linalg.vector_norm(direction, dim=-1, keepdim=True)
    target = torch.linalg.vector_norm(reference, dim=-1, keepdim=True)
    valid = size > (1e-8 * available_scale).clamp_min(torch.finfo(direction.real.dtype).tiny)
    safe = torch.where(valid, size, 1.)
    return torch.where(valid, direction * (target / safe), direction), valid.flatten()


def readouts(model, raw, actual_noise, metadata, *, restored):
    """Independent source diagnostic; actual noise never enters the learned model path."""
    action = SimulatorAction.pack(metadata.action.actions, raw.device)
    info = SimulatorObservation(action, metadata.expected_noise_power)
    start = restored.physical_start(raw, info)
    joint = restored.restore_from_start(start)
    gain_off = restored.restore_from_start(start, gain=False)
    predicted = joint.stages[0].disturbance
    scale = rms(raw)
    true_direction, direction_valid = at_rms(actual_noise, predicted, scale)
    known_dose, dose_valid = at_rms(predicted, actual_noise, scale)
    no_noise = restored.restore_from_start(start, first_stage_disturbance=torch.zeros_like(raw))
    direction = restored.restore_from_start(start, first_stage_disturbance=true_direction)
    dose = restored.restore_from_start(start, first_stage_disturbance=known_dose)
    oracle = restored.restore_from_start(start, first_stage_disturbance=actual_noise)

    def coherence(a, b):
        numerator = (a.conj() * b).mean(-1, keepdim=True)
        return numerator / (rms(a) * rms(b))

    def relative(wave):
        return (wave.abs().square().mean(-1, keepdim=True).sqrt() / scale).flatten().tolist()

    analog = raw - actual_noise
    diag = {
        "oracle_direction_comparable_dose_count": direction_valid.tolist(),
        "oracle_dose_comparable_dose_count": dose_valid.tolist(),
        "learnt_noise_signed_cosine": coherence(predicted, actual_noise).real.flatten().tolist(),
        "learnt_noise_signal_coherence": coherence(predicted, analog).abs().flatten().tolist(),
        "true_noise_signal_coherence": coherence(actual_noise, analog).abs().flatten().tolist(),
        "learnt_noise_rms": relative(predicted),
        "matched_oracle_direction_rms": relative(direction.stages[0].disturbance),
        "matched_oracle_dose_rms": relative(dose.stages[0].disturbance),
        "true_noise_rms": relative(actual_noise),
        "learned_vs_exact_source_noise_error_rms": relative(predicted - actual_noise),
    }
    return [raw, model(raw), model._restore(raw, solve_gain_mode="off").restored, joint.initial,
            gain_off.waveform, joint.stages[0].waveform, joint.waveform, no_noise.stages[0].waveform,
            no_noise.waveform, direction.stages[0].waveform, direction.waveform, dose.stages[0].waveform,
            oracle.stages[0].waveform, oracle.waveform], diag
