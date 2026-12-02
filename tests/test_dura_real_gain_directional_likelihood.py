import torch

from experiments.pamf_lora_main.dura_real_gain_directional_likelihood import direction_coefficients


def test_exact_combined_direction_keeps_both_steps_at_one():
    temporal = torch.ones((2, 32), dtype=torch.complex64)
    spectral = 1j * temporal
    variance = torch.ones((2, 1))

    weights = direction_coefficients(temporal + spectral, temporal, spectral, variance, variance)

    assert weights.shape == (2, 2)
    torch.testing.assert_close(weights, torch.ones_like(weights), rtol=0., atol=0.)


def test_receipt_can_strengthen_one_direction_and_dampen_the_other():
    temporal = torch.ones((2, 32), dtype=torch.complex64)
    spectral = 1j * temporal
    wanted = torch.stack((1.25 * temporal[0] + .75 * spectral[0], temporal[1] - spectral[1]))
    variance = torch.ones((2, 1))

    weights = direction_coefficients(wanted, temporal, spectral, variance, variance)

    assert weights[0, 0] > 1. and weights[0, 1] < 1.
    assert weights[1, 0] == 1. and weights[1, 1] == .5


def test_collinear_and_missing_directions_keep_a_finite_positive_solve():
    temporal = torch.ones((2, 32), dtype=torch.complex64, requires_grad=True)
    spectral = temporal.detach().clone()
    spectral[1].zero_()
    variance = torch.zeros((2, 1))

    weights = direction_coefficients(50. * temporal, temporal, spectral, variance, torch.ones_like(variance))

    assert weights.isfinite().all() and not weights.requires_grad
    assert (weights >= .5).all() and (weights <= 1.5).all()
    torch.testing.assert_close(weights[0, 0], weights[0, 1])
    assert weights[1, 1] == 1.
