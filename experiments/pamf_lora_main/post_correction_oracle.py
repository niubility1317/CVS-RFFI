"""Source-only reruns of the frozen inverse with measured post-correction power."""

import torch

from .observation_gain import POST_CORRECTION_NOISE_LIMIT, power, rms


MODES = ("raw", "learned", "off", "fixed_ridge015", "exact_first", "exact_second", "exact_both")
CONTRASTS = (
    ("learned", "strongest"), ("exact_first", "learned"), ("exact_second", "learned"),
    ("exact_both", "learned"), ("exact_both", "exact_first"), ("exact_both", "exact_second"),
    ("exact_both", "fixed_ridge015"), ("exact_both", "strongest"),
)


def remaining_power(corrected, noiseless):
    return (power(corrected - noiseless) / power(corrected).clamp_min(1e-12)).clamp(0., POST_CORRECTION_NOISE_LIMIT)


def substitute(model, raw, noiseless, stages):
    scale = rms(raw)
    stage = 0

    def replace_power(_module, inputs, learned):
        nonlocal stage
        stage += 1
        corrected = inputs[1]
        return remaining_power(corrected * scale, noiseless) if stage in stages else learned

    handle = model.post_correction_precision.register_forward_hook(replace_power)
    try:
        result = model._restore(raw, capture=True)
    finally:
        handle.remove()
    if stage != 2:
        raise ValueError("Expected both post-correction solves")
    return result


def readouts(model, raw, noiseless, _operator):
    cfg = model.config
    if (cfg.get("physical_inverse_ridge") != .15 or not cfg.get("post_correction_precision")
            or cfg.get("cg_steps") != 12 or cfg.get("second_stage_measurement") != "carried"):
        raise ValueError("Expected the frozen R175 adaptive precision and carried physical solve")
    learned = model._restore(raw, capture=True)
    powers = {"learned": learned}
    for mode, stages in (("exact_first", (1,)), ("exact_second", (2,)), ("exact_both", (1, 2))):
        powers[mode] = substitute(model, raw, noiseless, stages)
        torch.testing.assert_close(powers[mode].stages[0].post_correction.observation,
                                   learned.stages[0].post_correction.observation, rtol=0., atol=0.)
    torch.testing.assert_close(powers["exact_second"].stages[0].trajectory[2], learned.stages[0].trajectory[2],
                               rtol=0., atol=0.)
    outputs = dict(raw=raw, off=model._restore(raw, solve_gain_mode="off").restored,
                   fixed_ridge015=model._restore(raw, fixed_post_correction_ridge=.15).restored)
    reports = {}
    for mode, result in powers.items():
        outputs[mode] = result.restored
        for i, stage in enumerate(result.stages, 1):
            restored_power = stage.post_correction.noise_ratio
            measured_power = remaining_power(stage.post_correction.observation, noiseless)
            key = f"{mode}_stage{i}"
            reports[f"{key}_used_power_ratio"] = restored_power.flatten().tolist()
            reports[f"{key}_measured_power_ratio"] = measured_power.flatten().tolist()
            reports[f"{key}_weight"] = stage.solve_weight.flatten().tolist()
    return [outputs[mode] for mode in MODES], reports
