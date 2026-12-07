"""Separate final-step direction and magnitude in the frozen recognizer coordinate."""

import torch

from .observation_gain import rms


MODES = (
    "raw", "learned", "off", "stage_one", "quarter_second", "half_learned_step",
    "quarter_step_size_learned_direction", "learned_step_size_quarter_direction",
    "quarter_step_size_raw_direction", "quarter_step_reflect_raw",
)
CONTRASTS = (
    ("learned", "stage_one"), ("half_learned_step", "stage_one"), ("half_learned_step", "learned"),
    ("quarter_second", "learned"), ("quarter_second", "stage_one"),
    ("quarter_step_size_learned_direction", "quarter_second"),
    ("learned_step_size_quarter_direction", "learned"), ("learned_step_size_quarter_direction", "quarter_second"),
    ("quarter_step_size_raw_direction", "quarter_second"),
    ("quarter_step_reflect_raw", "quarter_second"),
    ("quarter_step_size_raw_direction", "quarter_step_reflect_raw"),
    ("quarter_second", "strongest"), ("quarter_step_size_raw_direction", "strongest"),
    ("half_learned_step", "strongest"), ("quarter_step_size_raw_direction", "primary_control"),
    ("quarter_step_size_raw_direction", "other_control"),
)


def step_controls(stage_one, learned, quarter_second, received):
    size = received.shape[-1]

    def norm(x):
        return torch.linalg.vector_norm(x, dim=-1, keepdim=True)

    floor = (1e-7 * norm(received)).clamp_min(torch.finfo(received.real.dtype).tiny)
    learned_step, quarter_step = learned - stage_one, quarter_second - stage_one
    to_raw = received - stage_one

    def unit_and_mask(direction):
        magnitude = norm(direction)
        valid = magnitude > floor
        unit = direction / torch.where(valid, magnitude, torch.ones_like(magnitude))
        return torch.where(valid, unit, 0.), valid

    def matched(direction, reference):
        unit, valid = unit_and_mask(direction)
        return torch.where(valid, norm(reference) * unit, reference), valid

    learned_direction, learned_valid = matched(learned_step, quarter_step)
    quarter_direction, quarter_valid = matched(quarter_step, learned_step)
    raw_direction, raw_valid = matched(to_raw, quarter_step)
    raw_unit, _ = unit_and_mask(to_raw)
    projection = (quarter_step.conj() * raw_unit).real.sum(-1, keepdim=True)
    flipped = quarter_step - 2. * projection * raw_unit
    controls = (learned_step * .5, learned_direction, quarter_direction, raw_direction, flipped)
    waves = [stage_one + step for step in controls]
    scale = rms(received)

    def relative(wave):
        return (norm(wave) / (size ** .5 * scale)).flatten().tolist()

    stats = {
        "stage_one_distance_from_raw": relative(to_raw),
        "quarter_signed_raw_projection": (projection / norm(quarter_step).clamp_min(floor)).flatten().tolist(),
        "learned_direction_nonzero_dose_count": learned_valid.flatten().tolist(),
        "quarter_direction_nonzero_dose_count": quarter_valid.flatten().tolist(),
        "raw_direction_nonzero_dose_count": raw_valid.flatten().tolist(),
    }
    for mode, wave in zip(MODES[1:2] + MODES[4:], (learned, quarter_second, *waves), strict=True):
        stats[f"{mode}_delivered_step_rms"] = relative(wave - stage_one)
        stats[f"{mode}_distance_from_raw"] = relative(wave - received)
    return waves, stats


def readouts(model, raw, _unused, _reference):
    if not model.config.get("observation_frame"):
        raise ValueError("Expected the frozen observed output coordinate")
    learned = model._restore(raw, capture=True)
    quarter = model._restore(raw, fixed_joint_dose=(None, .25), capture=True)
    first = learned.stages[0].trajectory[2]
    if not torch.equal(first, quarter.stages[0].trajectory[2]):
        raise ValueError("The matched second-stage branches need an identical first-stage state")
    stage_one = learned.timing.apply(first)
    off = model._restore(raw, solve_gain_mode="off").restored
    waves, stats = step_controls(stage_one, learned.restored, quarter.restored, raw)
    return [raw, learned.restored, off, stage_one, quarter.restored, *waves], stats
