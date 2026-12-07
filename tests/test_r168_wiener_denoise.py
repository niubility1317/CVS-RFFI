import pytest
import torch

from experiments.pamf_lora_main.r168_single_denoise import spectral_bands
from experiments.pamf_lora_main.r168_wiener_denoise import (
    WienerDenoiser, band_targets, oracle_edit, power_supervision, wiener_edit,
)


@pytest.mark.parametrize("length", (256, 8192))
def test_two_power_heads_and_waveform_loss_are_native_and_trainable(length):
    y = torch.randn(2, length, dtype=torch.complex64)
    signal = .7 * y
    noise_power = y.real.new_full((2, 1), .1)
    model = WienerDenoiser()
    bands, noise, useful = model.estimate(y)
    truth_n, truth_z = band_targets(y, signal, noise_power)
    edit = model(y)
    loss = power_supervision(noise, useful, truth_n, truth_z)
    loss = loss + (y - edit - signal).abs().square().mean()
    loss.backward()
    assert edit.shape == y.shape
    assert bands.shape[:2] == (2, 32)
    assert noise.shape == (2, 1) and useful.shape == (2, 32)
    assert (noise > 0).all() and (useful > 0).all()
    assert all(p.grad.isfinite().all() for p in model.parameters())


def test_exact_zero_noise_passes_through_and_equal_powers_keep_half():
    y = torch.randn(2, 256, dtype=torch.complex64)
    bands = spectral_bands(y)
    clean_power = torch.ones(2, 32)
    assert torch.count_nonzero(wiener_edit(bands, torch.zeros(2, 1), clean_power)) == 0
    torch.testing.assert_close(y - wiener_edit(bands, torch.ones(2, 1), clean_power), .5 * y)


def test_reference_gain_finds_projection_and_respects_direction():
    y = torch.randn(2, 256, dtype=torch.complex64)
    bands = spectral_bands(y)
    reference = torch.stack((.65 * y[0], 1.3 * y[1]))
    edit = oracle_edit(bands, spectral_bands(reference))
    torch.testing.assert_close(edit[0], .35 * y[0])
    assert edit[1].abs().max().item() < 1e-6
