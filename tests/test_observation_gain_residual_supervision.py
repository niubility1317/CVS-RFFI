from unittest.mock import patch

import pytest
import torch

from experiments.pamf_lora_main import observation_gain as restoration
from experiments.pamf_lora_main.observation_gain_clean_source import (
    DELIVERED_GAIN_RUN, GAIN_RESIDUAL_RUN, PROXIMAL_GAIN_RUN, TF_GAIN_RUN, TRIALS, readouts, recipe_for,
)
from experiments.pamf_lora_main.observation_gain_train import objective
from test_observation_gain_projected_direction import RECIPE


@pytest.mark.parametrize("space", ("observation", "adjoint"))
def test_residual_supervision_uses_the_same_forward_and_source_recipe(space):
    config = recipe_for(RECIPE, TRIALS[GAIN_RESIDUAL_RUN][f"rhs_{space}"])
    assert config["loss"].pop("gain_residual") == .375
    assert config["loss"].pop("gain_residual_space") == space
    assert config == recipe_for(RECIPE, TRIALS[PROXIMAL_GAIN_RUN]["framed_innovation"])
    assert readouts(GAIN_RESIDUAL_RUN) == readouts(PROXIMAL_GAIN_RUN)


@pytest.mark.parametrize("space,length", (("observation", 8192), ("adjoint", 256)))
def test_auxiliary_loss_reaches_only_the_gain_at_both_native_lengths(space, length):
    torch.manual_seed(972)
    config = recipe_for(RECIPE, TRIALS[GAIN_RESIDUAL_RUN][f"rhs_{space}"])
    model = restoration.ObservationGainRestorer(config["model"])
    iq = torch.randn(2, length, dtype=torch.complex64, requires_grad=True)
    signal = (.83 * iq.detach() + .15j).requires_grad_()
    gain = model.stage.innovation_gain
    evaluate_gain = gain.forward
    with patch.object(gain, "forward", wraps=evaluate_gain) as calls, patch.object(
        restoration, "normal_equation_noise_error", wraps=restoration.normal_equation_noise_error
    ) as projected:
        result = model._restore(iq, gain_residual_target=signal, gain_residual_space=space)
        assert calls.call_count == 4
        scale = restoration.rms(iq).detach()
        losses = []
        for solve_call, loss_call in zip(calls.call_args_list[::2], calls.call_args_list[1::2], strict=True):
            measurement, residual = loss_call.args
            assert not measurement.requires_grad and not residual.requires_grad
            for value, actual in zip(loss_call.args, solve_call.args, strict=True):
                torch.testing.assert_close(value, actual)
            target = signal.detach() / scale - measurement
            estimate = evaluate_gain(measurement, residual)
            losses.append((restoration.power(estimate - target) /
                           restoration.power(target).clamp_min(.01)).mean())
        if space == "observation":
            assert projected.call_count == 0
            torch.testing.assert_close(result.gain_residual_error, torch.stack(losses).mean())
        else:
            assert projected.call_count == 2
            for project_call, gain_call in zip(projected.call_args_list, calls.call_args_list[1::2], strict=True):
                torch.testing.assert_close(project_call.args[1], signal.detach() / scale - gain_call.args[0])
                assert project_call.kwargs["minimum_power"] == .01
    with torch.no_grad():
        ordinary = model._restore(iq)
        assert ordinary.gain_residual_error is None
        torch.testing.assert_close(result.restored, ordinary.restored, rtol=0, atol=0)
    result.gain_residual_error.backward()
    assert iq.grad is None and signal.grad is None
    gain_gradient = gain.net[-1].weight.grad
    assert gain_gradient.isfinite().all() and gain_gradient.abs().max() > 0
    assert all(p.grad is None for name, p in model.named_parameters() if "innovation_gain" not in name)


@pytest.mark.parametrize("space", ("observation", "adjoint"))
def test_source_objective_uses_known_signal_and_updates_the_coupled_model(space):
    torch.manual_seed(415)
    cfg = recipe_for(RECIPE, TRIALS[GAIN_RESIDUAL_RUN][f"rhs_{space}"])
    model = restoration.ObservationGainRestorer(cfg["model"])
    clean, probe = (torch.randn(2, 256, dtype=torch.complex64) for _ in range(2))
    noise = .25 * torch.randn(2, 2, 256, dtype=torch.complex64)
    signal = .85 * clean
    batch = dict(clean=clean, reference=clean, signal=signal, observed=signal[:, None] + noise, noise=noise,
                 causal=torch.tensor([False, True]), action_probe=probe,
                 probe_forward_target=probe, probe_adjoint_target=probe)
    total, terms = objective(model, batch, cfg["loss"])
    assert total.isfinite() and terms["gain_residual"].isfinite()
    total.backward()
    assert all(p.grad is None or p.grad.isfinite().all() for p in model.parameters())



@pytest.mark.parametrize("scope,length", (("gain", 8192), ("total", 256)))
def test_delivered_disturbance_claim_matches_forward_and_routes_gradients(scope, length):
    torch.manual_seed(1259)
    config = recipe_for(RECIPE, TRIALS[DELIVERED_GAIN_RUN][f"delivered_{scope}"])
    control = recipe_for(RECIPE, TRIALS[TF_GAIN_RUN]["tf_real"])
    assert config["model"] == control["model"]
    assert config["loss"] == {**control["loss"], "gain_residual_space": f"solve_{scope}"}
    assert readouts(DELIVERED_GAIN_RUN)[-2:] == ("solve_gain_off", "solve_gain_fixed_rms")
    model = restoration.ObservationGainRestorer(config["model"])
    with torch.no_grad():
        model.stage.direction.bias.fill_(.1)
    iq = torch.randn(2, length, dtype=torch.complex64, requires_grad=True)
    reference = (.85 * iq.detach() + .11j).requires_grad_()
    with patch.object(restoration, "delivered_disturbance_error",
                      wraps=restoration.delivered_disturbance_error) as loss:
        out = model._restore(iq, gain_residual_target=reference, gain_residual_space=f"solve_{scope}",
                             capture=True)
        assert loss.call_count == 2
        scale = restoration.rms(iq).detach()
        for call, stage in zip(loss.call_args_list, out.stages, strict=True):
            actual, target, resid, action, _, weight, steps = call.args
            assert (weight, steps) == (.7, 4)
            correction = -stage.innovation_edit / scale
            noise = stage.noise / scale
            prior = stage.trajectory[1] / scale
            expected_resid = iq / scale - action.apply(prior)
            if scope == "total":
                correction = correction - noise
                target_signal = reference / scale - iq / scale
            else:
                target_signal = reference / scale - iq / scale + noise
                expected_resid = expected_resid - noise
            torch.testing.assert_close(actual, correction)
            torch.testing.assert_close(target, target_signal)
            torch.testing.assert_close(resid, expected_resid)
    torch.testing.assert_close(model(iq), out.restored, rtol=0, atol=0)
    out.gain_residual_error.backward()
    assert iq.grad is None and reference.grad is None
    learned = {name for name, value in model.named_parameters() if value.grad is not None}
    assert all(name.startswith("stage.") and not name.startswith("stage.prior.") for name in learned)
    assert any(name.startswith("stage.innovation_gain.") for name in learned)
    assert any(name.startswith("stage.direction.") for name in learned) == (scope == "total")
    assert any(name.startswith("stage.gain.") for name in learned) == (scope == "total")
