import pytest
import torch

from experiments.pamf_lora_main.observation_gain import ObservationGainRestorer
from experiments.pamf_lora_main.observation_gain_clean_source import (
    OPERATOR_PROBE_RUN, SOLVER_PROBE_RUN, TRIALS, recipe_for,
)
from experiments.pamf_lora_main.observation_gain_train import objective
from test_observation_gain_projected_direction import RECIPE


def test_registered_variants_match_probe_budget_and_change_only_observation_strength():
    old = recipe_for(RECIPE, TRIALS[OPERATOR_PROBE_RUN]["forward_adjoint"])
    fixed = recipe_for(RECIPE, TRIALS[SOLVER_PROBE_RUN]["fixed_probe"])
    stronger = recipe_for(RECIPE, TRIALS[SOLVER_PROBE_RUN]["stronger_probe"])
    assert fixed["loss"]["operator_probe_solve"] == old["loss"]["operator_probe_adjoint"] == .375
    assert fixed["loss"]["operator_probe_adjoint"] == 0.
    assert fixed["loss"]["operator_probe_forward"] == stronger["loss"]["operator_probe_forward"] == .375
    assert fixed["model"] == old["model"]
    assert stronger["model"]["solve_strength"] == 3.
    stronger["model"]["solve_strength"] = fixed["model"]["solve_strength"]
    assert fixed == stronger


@pytest.mark.parametrize("length", (256, 8192))
def test_matching_probe_is_fixed_point_and_training_probe_cannot_change_the_restored_iq(length):
    cfg = recipe_for(RECIPE, TRIALS[SOLVER_PROBE_RUN]["fixed_probe"])["model"]
    model = ObservationGainRestorer(cfg)
    raw, probe = (torch.randn(2, length, dtype=torch.complex64) for _ in range(2))
    with torch.no_grad():
        measured = model._restore(raw, action_probe=probe).probe_forward
        solved = model._restore(raw, action_probe=probe, probe_observation=measured)
        perturbed = model._restore(raw, action_probe=probe, probe_observation=.65 * measured)
        torch.testing.assert_close(probe, solved.probe_solution, atol=0, rtol=0)
        assert (perturbed.probe_solution - probe).abs().mean().item() > .01
        torch.testing.assert_close(model(raw), perturbed.restored, atol=0, rtol=0)
        assert model._restore(raw).probe_solution is None


def test_solve_probe_loss_backpropagates_to_the_receive_action():
    recipe = recipe_for(RECIPE, TRIALS[SOLVER_PROBE_RUN]["stronger_probe"])
    model = ObservationGainRestorer(recipe["model"])
    clean, probe = (torch.randn(2, 256, dtype=torch.complex64) for _ in range(2))
    noise = .05 * torch.randn(2, 2, 256, dtype=torch.complex64)
    batch = dict(clean=clean, reference=clean, signal=clean, observed=clean[:, None] + noise,
                 noise=noise, causal=torch.tensor([False, True]), action_probe=probe,
                 probe_forward_target=.72j * probe)
    _, costs = objective(model, batch, recipe["loss"])
    costs["operator_probe_solve"].backward()
    grad = model.fir.net[-1].weight.grad
    assert grad is not None and torch.isfinite(grad).all() and grad.abs().max().item() > 0
