import torch

from experiments.pamf_lora_main.dura_real_gain_step_control import (
    StepMeasurementEdit,
    step_features,
)


def test_step_head_starts_at_full_update_and_learns_a_bounded_multiplier():
    head = StepMeasurementEdit()
    sample = torch.randn(4, 6)

    initial = head.multiplier(sample)
    torch.testing.assert_close(initial, torch.ones_like(initial), rtol=0., atol=0.)
    initial.sum().backward()
    assert head.step_head[-1].bias.grad.abs().item() > 0.

    with torch.no_grad():
        head.step_head[-1].bias.fill_(-2.)
        smaller = head.multiplier(sample)
        head.step_head[-1].bias.fill_(2.)
        larger = head.multiplier(sample)
    assert (0. < smaller).all() and (smaller < 1.).all()
    assert (1. < larger).all() and (larger < 1.5).all()


def test_projection_features_distinguish_repair_from_increased_residual():
    received = torch.ones((2, 32), dtype=torch.complex64)
    residual = received / 2.
    change = residual.clone()
    change[1] *= -1.
    scalar = torch.ones((2, 1))

    features = step_features(received, residual, residual, change, scalar, scalar, scalar)

    assert features.shape == (2, 6)
    assert features.isfinite().all()
    assert features[0, 4] > .99 and features[1, 4] < -.99
    assert features[0, 5] < 0. and features[1, 5] > 0.


def test_zero_edit_has_finite_features_and_does_not_create_gradient_state():
    observed = torch.ones((2, 32), dtype=torch.complex64, requires_grad=True)
    zeros = torch.zeros_like(observed)
    units = torch.ones((2, 1))
    features = step_features(observed, zeros, zeros, zeros, units, units, units)
    assert features.isfinite().all()
    assert not features.requires_grad
