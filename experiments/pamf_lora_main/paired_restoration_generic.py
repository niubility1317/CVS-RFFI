"""Generic source-only paired views on a shared per-packet amplitude scale."""

import torch

from experiments.pamf_lora_main.w24_native_dura import capture_scale, source_pair


def generic_pair_views(raw, generator):
    """Generate two generic source views with the same normalized clean reference."""
    if raw.ndim != 2 or not raw.is_complex() or not len(raw):
        raise ValueError('Expected a nonempty complex packet batch')
    clean_left, left, _, _ = source_pair(raw, generator)
    clean_right, right, _, _ = source_pair(raw, generator)
    left_scale = capture_scale(clean_left)
    right_scale = capture_scale(clean_right)
    clean_left = clean_left / left_scale
    clean_right = clean_right / right_scale
    torch.testing.assert_close(clean_left, clean_right, atol=2.e-6, rtol=2.e-6)
    return clean_left, left / left_scale, right / right_scale
