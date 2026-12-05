import math

import torch

from experiments.pamf_lora_main.observation_gain_train import (
    phase_cycles_from_rotation,
    source_phase_cycles,
)
from experiments.pamf_lora_main.shared_iq_restorer import delay_wave


def test_source_phase_matches_model_coordinate_on_native_lengths():
    torch.manual_seed(7)
    for length in (256, 8192):
        time = torch.arange(length, dtype=torch.float32)
        reference = torch.complex(torch.randn(2, length), torch.randn(2, length))
        rotation = torch.polar(torch.ones(length), 2 * math.pi * 3.25 * time / length)
        signal = reference * rotation
        signal[1] = delay_wave(signal[1], 24)
        causal = torch.tensor([False, True])
        target = source_phase_cycles(reference, signal, causal, 8.)
        torch.testing.assert_close(target, torch.tensor([3.25, 3.25]))
        slope = torch.tensor(3.25, requires_grad=True)
        position = torch.linspace(-1., 1., length)
        angle = 2 * math.pi * slope * time / length + 1.57 * position.square()
        model_rotation = torch.polar(torch.ones_like(angle), angle)[None, :]
        inferred = phase_cycles_from_rotation(model_rotation)
        torch.testing.assert_close(inferred, slope[None], atol=2e-5, rtol=2e-5)
        inferred.sum().backward()
        torch.testing.assert_close(slope.grad, torch.tensor(1.), atol=2e-5, rtol=2e-5)
