import pytest
import torch

from experiments.pamf_lora_main.observation_gain import ObservationGainRestorer
from experiments.pamf_lora_main.observation_gain_clean_source import (
    OPERATOR_PROBE_RUN, SOURCE_SIGNAL_SOLVE_RUN, TRIALS, recipe_for,
)
from experiments.pamf_lora_main.observation_gain_train import objective
from test_observation_gain_projected_direction import RECIPE


def source_recipe(arm):
    return recipe_for(RECIPE, TRIALS[SOURCE_SIGNAL_SOLVE_RUN][arm])


def test_both_arms_use_the_same_deployed_model_and_loss_budget():
    baseline = recipe_for(RECIPE, TRIALS[OPERATOR_PROBE_RUN]["forward_adjoint"])
    detached = source_recipe("detached_prior")
    joint = source_recipe("joint_prior")
    assert detached["model"] == joint["model"] == baseline["model"]
    for recipe, detach in ((detached, True), (joint, False)):
        assert recipe["loss"].pop("source_signal_detach_prior") is detach
        assert recipe["loss"].pop("source_signal_solve") == baseline["loss"]["operator_probe_adjoint"]
        assert recipe["loss"]["operator_probe_adjoint"] == 0.
        recipe["loss"]["operator_probe_adjoint"] = baseline["loss"]["operator_probe_adjoint"]
        assert recipe == baseline


@pytest.mark.parametrize("length", (256, 8192))
def test_source_observation_changes_only_the_auxiliary_solve(length):
    model = ObservationGainRestorer(source_recipe("joint_prior")["model"])
    raw, clean_signal = (torch.randn(2, length, dtype=torch.complex64) for _ in range(2))
    with torch.no_grad():
        expected = model(raw)
        first = model._restore(raw, source_signal=clean_signal)
        second = model._restore(raw, source_signal=1j * clean_signal)
        torch.testing.assert_close(first.restored, expected, atol=0, rtol=0)
        torch.testing.assert_close(second.restored, expected, atol=0, rtol=0)
        assert (first.source_signal_solution - second.source_signal_solution).abs().mean().item() > .05
        assert model._restore(raw).source_signal_solution is None


@pytest.mark.parametrize(("arm", "prior_grad"), (("detached_prior", False), ("joint_prior", True)))
def test_auxiliary_signal_loss_reaches_receive_action_and_the_requested_prior(arm, prior_grad):
    recipe = source_recipe(arm)
    model = ObservationGainRestorer(recipe["model"])
    reference, probe = (torch.randn(2, 256, dtype=torch.complex64) for _ in range(2))
    signal = (.6 + .5j) * reference
    noise = .08 * torch.randn(2, 2, 256, dtype=torch.complex64)
    batch = dict(clean=reference, reference=reference, signal=signal, observed=signal[:, None] + noise,
                 noise=noise, causal=torch.tensor([False, True]), action_probe=probe,
                 probe_forward_target=(.6 + .5j) * probe)
    total, parts = objective(model, batch, recipe["loss"])
    loss = parts["source_signal_solve"]
    assert torch.isfinite(total) and torch.isfinite(loss)
    loss.backward()
    grad = model.fir.net[-1].weight.grad
    assert torch.isfinite(grad).all() and grad.abs().max() > 0
    actual_prior_grad = model.stage.prior.weight.grad
    if prior_grad:
        assert torch.isfinite(actual_prior_grad).all() and actual_prior_grad.abs().max() > 0
    else:
        assert actual_prior_grad is None
