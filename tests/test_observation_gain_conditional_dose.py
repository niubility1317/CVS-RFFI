import pytest
import torch

from experiments.pamf_lora_main.observation_gain import ObservationGainRestorer, noise_dose_error
from experiments.pamf_lora_main.observation_gain_clean_source import (
    CONDITIONAL_DOSE_RUN, PROJECTED_DIRECTION_RUN, TRIALS, recipe_for,
)
from experiments.pamf_lora_main.observation_gain_train import objective
from experiments.pamf_lora_main.shared_iq_restorer import PacketTiming
from test_observation_gain_projected_direction import RECIPE


def test_dose_recipe_changes_only_half_the_waveform_noise_objective():
    ref = recipe_for(RECIPE, TRIALS[PROJECTED_DIRECTION_RUN]["mixed_direction"])
    for arm, loss in (("observed_dose", "noise_dose"), ("projected_dose", "projected_noise_dose")):
        recipe = recipe_for(RECIPE, TRIALS[CONDITIONAL_DOSE_RUN][arm])
        assert recipe["loss"]["noise"] == recipe["loss"].pop(loss) == .5
        recipe["loss"]["noise"] = 1
        assert recipe == ref


@pytest.mark.parametrize("length", (256, 8192))
def test_dose_error_is_radial_and_clips_negative_alignment(length):
    direction = torch.ones(1, length, dtype=torch.complex64)
    target = (2 + 5j) * direction
    estimate = (.25 * direction).requires_grad_()
    assert noise_dose_error(2 * direction, target).item() == 0
    torch.testing.assert_close(noise_dose_error(-estimate, target), torch.tensor(.0625))
    loss = noise_dose_error(estimate, target)
    loss.backward()
    torch.testing.assert_close(estimate.grad, (-3.5 / length) * direction)
    empty = torch.zeros_like(direction, requires_grad=True)
    noise_dose_error(empty, target).backward()
    torch.testing.assert_close(empty.grad, empty)


def test_weighted_projection_changes_optimal_dose_without_direct_operator_gradient():
    length = 256
    cfg = recipe_for(RECIPE, TRIALS[CONDITIONAL_DOSE_RUN]["projected_dose"])["model"]
    model = ObservationGainRestorer(cfg)
    dc = torch.ones((1, length), dtype=torch.complex64)
    direction = dc.clone()
    direction[:, ::2] += 1
    direction[:, 1::2] -= 1
    zeros = torch.zeros((1, 1))
    action = model.receive_action(direction, direction, PacketTiming(zeros, zeros, 24), torch.zeros_like(direction))
    weights = torch.cat((torch.ones(1, length // 2), 2 * torch.ones(1, length // 2)), dim=-1).requires_grad_()
    target = 2 * dc
    assert noise_dose_error(direction, target).item() < 1e-10
    loss = noise_dose_error(direction.requires_grad_(), target, action, weights)
    loss.backward()
    assert loss.item() > 0
    assert weights.grad is None and all(p.grad is None for p in model.parameters())
    assert torch.isfinite(direction.grad).all() and direction.grad.abs().max() > 0


@pytest.mark.parametrize(("arm", "loss_name"), (("observed_dose", "noise_dose"), ("projected_dose", "projected_noise_dose")))
def test_dose_objective_runs_finite_backward_and_leaves_inference_unchanged(arm, loss_name):
    cfg = recipe_for(RECIPE, TRIALS[CONDITIONAL_DOSE_RUN][arm])
    model = ObservationGainRestorer(cfg["model"])
    clean, probe = (torch.randn(2, 256, dtype=torch.complex64) for _ in range(2))
    noise = .08 * torch.randn(2, 2, 256, dtype=torch.complex64)
    batch = dict(clean=clean, reference=clean, signal=clean, observed=clean[:, None] + noise,
                 noise=noise, causal=torch.tensor([False, True]), action_probe=probe,
                 probe_forward_target=probe, probe_adjoint_target=probe)
    total, costs = objective(model, batch, cfg["loss"])
    assert torch.isfinite(total) and torch.isfinite(costs[loss_name])
    total.backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    with torch.no_grad():
        flat = batch["observed"].flatten(0, 1)
        tracked = model._restore(flat, dose_supervision=noise.flatten(0, 1))
        assert tracked.projected_dose_error is not None
        torch.testing.assert_close(model(flat), tracked.restored, rtol=0, atol=0)
