from unittest.mock import patch

import pytest
import torch

from experiments.pamf_lora_main import observation_gain as restoration
from experiments.pamf_lora_main.observation_gain_clean_source import (
    INNOVATION_GAIN_RUN, PROXIMAL_GAIN_RUN, READOUTS, SOLVE_GAIN_READOUTS, TRIALS, readouts, recipe_for,
)
from experiments.pamf_lora_main.observation_gain_train import objective
from test_observation_gain_projected_direction import RECIPE


ARMS = ("global_innovation", "framed_innovation")


def recipe(arm):
    return recipe_for(RECIPE, TRIALS[PROXIMAL_GAIN_RUN][arm])


def test_matched_recipes_and_historical_readouts():
    for arm in ARMS:
        config = recipe(arm)
        assert config["model"].pop("innovation_at_solve") is True
        assert config == recipe_for(RECIPE, TRIALS[INNOVATION_GAIN_RUN][arm])
    assert readouts(PROXIMAL_GAIN_RUN) == (*READOUTS, *SOLVE_GAIN_READOUTS)
    assert readouts(INNOVATION_GAIN_RUN) == READOUTS


@pytest.mark.parametrize("arm", ARMS)
@pytest.mark.parametrize("length", (256, 8192))
def test_gain_only_changes_the_right_hand_side_of_the_two_normal_equations(arm, length):
    torch.manual_seed(415)
    model = restoration.ObservationGainRestorer(recipe(arm)["model"])
    iq = torch.randn(2, length, dtype=torch.complex64)
    gain = model.stage.innovation_gain
    with torch.no_grad():
        model.phase[-1].bias[0] = .1
        inactive = model._restore(iq, solve_gain_mode="off")
        torch.testing.assert_close(model(iq), inactive.restored)
        gain.net[-1].bias[0] = -.4
        with patch.object(restoration, "proximal", wraps=restoration.proximal) as solve:
            learned = model._restore(iq)
        assert solve.call_count == 2 and learned.restored.shape == iq.shape
        assert not torch.allclose(inactive.restored, learned.restored)
        for stage, call in zip(learned.stages, solve.call_args_list, strict=True):
            prior, measurement, action, weight, steps, _ = call.args
            residual = measurement - action.apply(prior)
            assert weight == .7 and steps == 2
            torch.testing.assert_close(measurement, (iq - stage.noise) / restoration.rms(iq))
            torch.testing.assert_close(call.kwargs["observation_residual"],
                                       (1 + .35 * gain.net[-1].bias.tanh()) * residual)
        gain.net[-1].weight.normal_(0., .05)
        evaluate_gain = gain.forward
        with patch.object(gain, "forward", wraps=evaluate_gain) as intervention:
            fixed = model._restore(iq, solve_gain_mode="fixed_rms")
            for stage, call in zip(fixed.stages, intervention.call_args_list, strict=True):
                measurement, residual = call.args
                expected = evaluate_gain(measurement, residual)
                # The sign and total energy are retained by the scalar control.
                scalar_edit = -stage.innovation_edit / restoration.rms(iq)
                torch.testing.assert_close(restoration.rms(scalar_edit), restoration.rms(expected))
                torch.testing.assert_close(restoration.real_fraction(scalar_edit, residual).sign(),
                                           restoration.real_fraction(expected, residual).sign())
        assert all(stage.innovation_edit is None for stage in inactive.stages)
        torch.testing.assert_close(learned.stages[0].noise, inactive.stages[0].noise)


@pytest.mark.parametrize("arm", ARMS)
def test_shared_source_objective_trains_the_gain_through_the_solve(arm):
    torch.manual_seed(612)
    config = recipe(arm)
    model = restoration.ObservationGainRestorer(config["model"])
    clean, probe = (torch.randn(2, 256, dtype=torch.complex64) for _ in range(2))
    noise = .12 * torch.randn(2, 2, 256, dtype=torch.complex64)
    batch = dict(clean=clean, reference=clean, signal=clean, observed=clean[:, None] + noise, noise=noise,
                 causal=torch.tensor([False, True]), action_probe=probe,
                 probe_forward_target=probe, probe_adjoint_target=probe)
    total, _ = objective(model, batch, config["loss"])
    assert torch.isfinite(total)
    total.backward()
    gradient = model.stage.innovation_gain.net[-1].weight.grad
    assert gradient.isfinite().all() and gradient.abs().max() > 0
