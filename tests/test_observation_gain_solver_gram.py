from unittest.mock import patch

import pytest
import torch

from experiments.pamf_lora_main import observation_gain as restoration
from experiments.pamf_lora_main.observation_gain_clean_source import (
    GAIN_RESIDUAL_RUN, SOLVE_GRAM_RUN, TRIALS, readouts, recipe_for, solve_at_other_weight,
)
from experiments.pamf_lora_main.observation_gain_train import normal_gram_error, objective, weighted_probe_gram
from experiments.pamf_lora_main.shared_iq_restorer import apply_precision
from test_observation_gain_projected_direction import RECIPE


def recipe(arm):
    return recipe_for(RECIPE, TRIALS[SOLVE_GRAM_RUN][arm])


@pytest.mark.parametrize("length", (256, 8192))
def test_weighted_gram_matches_the_solver_action_and_penalizes_cross_error(length):
    torch.manual_seed(612)
    source = torch.randn(2, length, dtype=torch.complex64)
    target = torch.stack((source, .7 * source + .1j), dim=1)
    basis_rms = torch.tensor([.7, 1.2])[None, :, None]
    precision = torch.linspace(.55, 1.45, length)[None].expand(2, -1)
    normal = weighted_probe_gram(target, basis_rms, precision)
    waves = target / basis_rms
    weighted = apply_precision(waves, precision[:, None, :])
    expected = (waves.conj()[:, :, None] * weighted[:, None, :]).real.mean(-1)
    torch.testing.assert_close(normal, expected)
    torch.testing.assert_close(normal_gram_error(target, target, basis_rms, precision), torch.zeros(()))

    flipped = (target * torch.tensor([1., -1.])[None, :, None]).requires_grad_()
    estimate = weighted_probe_gram(flipped, basis_rms, precision)
    torch.testing.assert_close(estimate.diagonal(dim1=-2, dim2=-1), normal.diagonal(dim1=-2, dim2=-1))
    loss = normal_gram_error(flipped, target, basis_rms, precision)
    assert loss > .1
    loss.backward()
    assert flipped.grad.isfinite().all() and flipped.grad.abs().max() > 0


@pytest.mark.parametrize("arm,weight", (("gram_base", .7), ("gram_stronger", 3.)))
def test_matched_training_and_same_weight_counterfactual(arm, weight):
    cfg = recipe(arm)
    base = recipe_for(RECIPE, TRIALS[GAIN_RESIDUAL_RUN]["rhs_adjoint"])
    assert cfg["model"] == dict(base["model"], solve_strength=weight, cg_steps=4)
    assert cfg["loss"] == dict(base["loss"], operator_normal_gram=.375)
    assert cfg["optimizer"] == base["optimizer"]
    assert readouts(SOLVE_GRAM_RUN) == (*readouts(GAIN_RESIDUAL_RUN), "other_solve_weight")
    torch.manual_seed(627)
    model = restoration.ObservationGainRestorer(cfg["model"])
    clean, probe = (torch.randn(2, 256, dtype=torch.complex64) for _ in range(2))
    noise = .18 * torch.randn(2, 2, 256, dtype=torch.complex64)
    signal = (.83 + .15j) * clean
    batch = dict(clean=clean, reference=clean, signal=signal, observed=signal[:, None] + noise, noise=noise,
                 causal=torch.tensor([False, True]), action_probe=probe,
                 probe_forward_target=(.83 + .15j) * probe, probe_adjoint_target=(.83 - .15j) * probe)
    total, losses = objective(model, batch, cfg["loss"])
    gram = losses["operator_normal_gram"]
    assert total.isfinite() and gram.isfinite() and gram > 0
    gram.backward()
    assert any(parameter.grad is not None and parameter.grad.abs().max() > 0 for parameter in model.phase.parameters())
    assert all(p.grad is None for p in model.stage.innovation_gain.parameters())
    with torch.no_grad(), patch.object(restoration, "proximal", wraps=restoration.proximal) as solve:
        alternative = solve_at_other_weight(model, clean)
        assert alternative.isfinite().all() and solve.call_count == 2
        other = 3. if weight == .7 else .7
        assert all(call.args[3:5] == (other, 4) for call in solve.call_args_list)
    assert model.config["solve_strength"] == weight
