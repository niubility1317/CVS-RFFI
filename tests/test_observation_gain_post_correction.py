import pytest
import torch
from torch.nn import functional as F

from experiments.pamf_lora_main import observation_gain as gain
from experiments.pamf_lora_main import observation_gain_clean_source as source
from experiments.pamf_lora_main.observation_gain_train import objective
from test_observation_gain_joint_dose import config


def adaptive_recipe():
    return config(source.POST_CORRECTION_PRECISION_RUN, "remaining_noise")


@pytest.mark.parametrize("length", [256, 8192])
@torch.no_grad()
def test_calibrated_ridge_solves_with_the_observation_that_was_actually_corrected(length):
    torch.manual_seed(175)
    recipe = adaptive_recipe()
    model = gain.ObservationGainRestorer(recipe["model"]).eval()
    model.stage.direction.bias.fill_(.10)
    model.stage.innovation_gain.net[-1].bias.fill_(.30)
    head = model.post_correction_precision.net
    head[0].weight.zero_()
    head[0].bias.zero_()
    head[0].weight[0, 0] = 4.
    head[-1].weight[0, 0] = 1.
    iq = .06 * torch.randn(2, length, dtype=torch.complex64)
    iq[0] += .15
    result = model._restore(iq, capture=True, capture_joint=True)
    scale = gain.rms(iq)
    anchor = gain.PHYSICAL_INVERSE_ANCHOR_RIDGE
    for stage in result.stages:
        read = stage.post_correction
        eq = stage.equation
        previous = stage.observation_offset if stage.observation_offset is not None else torch.zeros_like(iq)
        adjusted = iq - previous - stage.noise - stage.joint_dose * stage.innovation_edit
        torch.testing.assert_close(read.observation, adjusted)
        weight = (anchor + read.noise_ratio).reciprocal()
        assert not torch.isclose(weight[0], weight[1]).all()
        torch.testing.assert_close(eq.weight, weight)
        adjusted = adjusted / scale
        wave = stage.trajectory[2] / scale
        lhs = wave + weight * eq.action.adjoint(eq.action.apply(wave))
        rhs = weight * (eq.action.adjoint(adjusted) + anchor * result.timing.advance(adjusted)) + eq.prior_rhs
        torch.testing.assert_close(lhs, rhs, rtol=2e-4, atol=2e-5)

    torch.testing.assert_close(model(iq), result.restored)
    fixed = model._restore(iq, capture=True, capture_joint=True, fixed_post_correction_ridge=.05)
    for stage in fixed.stages:
        torch.testing.assert_close(stage.equation.weight, torch.full_like(scale, 20.))
    torch.testing.assert_close(fixed.stages[0].post_correction.observation,
                               result.stages[0].post_correction.observation)
    assert (fixed.restored - result.restored).abs().max() > 1e-5


def test_remaining_noise_supervision_uses_both_delivered_observations_and_only_trains_calibrator():
    torch.manual_seed(175)
    recipe = adaptive_recipe()
    model = gain.ObservationGainRestorer(recipe["model"])
    clean, probe = (torch.randn(2, 256, dtype=torch.complex64) for _ in range(2))
    channel = .91 + .14j
    signal = (channel * clean).requires_grad_()
    noise = .15 * torch.randn(2, 2, 256, dtype=torch.complex64)
    observed = signal.detach()[:, None] + noise
    batch = dict(clean=clean, reference=clean, signal=signal, observed=observed, noise=noise,
                 causal=torch.tensor([False, True]), action_probe=probe,
                 probe_forward_target=channel * probe, probe_adjoint_target=channel.conjugate() * probe)
    total, terms = objective(model, batch, recipe["loss"])
    observed_result = model._restore(observed.flatten(0, 1), capture=True)
    clean_result = model._restore(clean, capture=True)
    anchor = gain.PHYSICAL_INVERSE_ANCHOR_RIDGE
    errors = []
    for result, expected in ((observed_result, signal.repeat_interleave(2, dim=0)), (clean_result, clean)):
        for stage in result.stages:
            read = stage.post_correction
            true_ratio = (gain.power(read.observation - expected) /
                          gain.power(read.observation).clamp_min(1e-12)).clamp(0., 1.)
            errors.append(F.smooth_l1_loss((anchor + read.noise_ratio).log(), (anchor + true_ratio).log()))
    torch.testing.assert_close(terms["remaining_noise_calibration"], sum(errors) / len(errors))
    assert total.isfinite()
    terms["remaining_noise_calibration"].backward()
    assert model.post_correction_precision.net[-1].bias.grad.norm() > 0.
    assert model.stage.direction.bias.grad is None
    assert model.stage.innovation_gain.net[-1].bias.grad is None
    assert signal.grad is None
