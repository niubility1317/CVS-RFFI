from unittest.mock import patch

import pytest
import torch

from experiments.pamf_lora_main import observation_gain as restoration
from experiments.pamf_lora_main.observation_gain_clean_source import (
    INNOVATION_GAIN_RUN, OPERATOR_PROBE_RUN, TRIALS, recipe_for,
)
from experiments.pamf_lora_main.observation_gain_train import objective
from test_observation_gain_projected_direction import RECIPE


def recipe(arm):
    return recipe_for(RECIPE, TRIALS[INNOVATION_GAIN_RUN][arm])


@pytest.mark.parametrize("arm,window", (("global_innovation", 0), ("framed_innovation", 128)))
def test_the_matched_recipe_only_adds_the_same_size_residual_gain(arm, window):
    config = recipe(arm)
    base = recipe_for(RECIPE, TRIALS[OPERATOR_PROBE_RUN]["forward_adjoint"])
    assert config["model"].pop("innovation_gain_window") == window
    assert config == base
    gain = restoration.InnovationGain(window)
    assert sum(weight.numel() for weight in gain.parameters()) == 193


@pytest.mark.parametrize("arm", ("global_innovation", "framed_innovation"))
@pytest.mark.parametrize("length", (256, 8192))
def test_signed_residual_edit_reaches_both_native_length_solves(arm, length):
    torch.manual_seed(415)
    received = torch.randn(2, length, dtype=torch.complex64)
    model = restoration.ObservationGainRestorer(recipe(arm)["model"])
    gain = model.stage.innovation_gain
    scale = restoration.rms(received)
    with torch.no_grad():
        # An identity initialization otherwise leaves almost no residual on some packets.
        model.phase[-1].bias[0] = .1
        model.stage.direction.bias[0] = .05
        initial = model._restore(received, capture=True)
        for stage in initial.stages:
            torch.testing.assert_close(stage.innovation_edit, torch.zeros_like(received))
        for sign in (-1., 1.):
            gain.net[-1].bias.fill_(3. * sign)
            with patch.object(restoration, "proximal", wraps=restoration.proximal) as solve:
                result = model._restore(received, capture=True)
            assert result.restored.shape == received.shape and result.restored.isfinite().all()
            assert solve.call_count == 2
            for call, stage in zip(solve.call_args_list, result.stages, strict=True):
                innovation = stage.trajectory[0]
                torch.testing.assert_close(stage.innovation_edit, .35 * gain.net[-1].bias.tanh() * innovation)
                torch.testing.assert_close(call.args[1], (received - stage.noise) / scale)
            assert not torch.allclose(result.restored, initial.restored)
        fixed = model._restore(received, gain_mode="fixed_rms")
        assert all(stage.innovation_edit is None for stage in fixed.stages)
        torch.testing.assert_close(restoration.rms(fixed.stages[0].noise),
                                   restoration.rms(result.stages[0].noise))
        off = model._restore(received, gain_mode="off")
        assert all(stage.noise is None and stage.innovation_edit is None for stage in off.stages)


@pytest.mark.parametrize("arm", ("global_innovation", "framed_innovation"))
def test_source_objective_updates_the_new_gain_without_auxiliary_labels(arm):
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
    assert torch.isfinite(gradient).all() and gradient.abs().max() > 0
