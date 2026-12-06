from unittest.mock import patch

import pytest
import torch

from experiments.pamf_lora_main import observation_gain as restoration
from experiments.pamf_lora_main.observation_gain_clean_source import (
    SOLVE_GRAM_RUN, TF_GAIN_RUN, TRIALS, readouts, recipe_for,
)
from experiments.pamf_lora_main.observation_gain_train import objective
from test_observation_gain_projected_direction import RECIPE


def recipe(arm):
    return recipe_for(RECIPE, TRIALS[TF_GAIN_RUN][arm])


@pytest.mark.parametrize("length", (256, 8192))
def test_contextual_quadrature_changes_direction_without_exceeding_the_gain_bound(length):
    torch.manual_seed(612)
    received, residual = (torch.randn(2, length, dtype=torch.complex64) for _ in range(2))
    real = restoration.TimeFrequencyInnovationGain(128, quadrature=False)
    complex_gain = restoration.TimeFrequencyInnovationGain(128, quadrature=True)
    with torch.no_grad():
        torch.testing.assert_close(real(received, residual), torch.zeros_like(residual))
        torch.testing.assert_close(complex_gain(received, residual), torch.zeros_like(residual))
        real.net[-1].bias.fill_(4.)
        complex_gain.net[-1].bias.copy_(torch.tensor([4., -4.]))
        scalar = real.net[-1].bias.tanh()[0] * .35
        _, coefficient = complex_gain.spectrum_and_gain(received, residual)
        assert (coefficient.abs() <= .350001).all() and coefficient.imag.max() < 0
        full, quadrature = complex_gain.components(received, residual)
        _, parallel = complex_gain.components(received, residual, inphase=True)
        torch.testing.assert_close(real(received, residual), scalar * residual)
        torch.testing.assert_close(full, complex_gain(received, residual), atol=0, rtol=0)
        torch.testing.assert_close(quadrature, -1j * (.35 / 2**.5) * residual)
        torch.testing.assert_close(parallel + quadrature, full)


def test_matched_readout_removes_only_the_quadrature_at_the_same_first_stage_rms():
    torch.manual_seed(251)
    model = restoration.ObservationGainRestorer(recipe("tf_complex")["model"])
    raw = torch.randn(2, 256, dtype=torch.complex64)
    with torch.no_grad():
        model.phase[-1].bias[0] = .12
        model.stage.innovation_gain.net[-1].bias.copy_(torch.tensor([.68, -.82]))
        learned = model._restore(raw, capture=True)
        torch.testing.assert_close(model(raw), learned.restored, atol=0, rtol=0)
        with patch.object(restoration, "proximal", wraps=restoration.proximal) as solve:
            inphase = model._restore(raw, solve_gain_mode="inphase_equal")
        assert solve.call_count == 2 and not torch.allclose(learned.restored, inphase.restored)
        torch.testing.assert_close(restoration.rms(learned.stages[0].innovation_edit),
                                   restoration.rms(inphase.stages[0].innovation_edit))
        assert all(stage.quadrature_edit is None for stage in inphase.stages)
        assert all(stage.inphase_dose_match.all() for stage in inphase.stages)
        assert restoration.rms(learned.stages[0].quadrature_edit).min() > .01
        for stage, call in zip(inphase.stages, solve.call_args_list, strict=True):
            prior, measurement, action, weight, steps, _ = call.args
            assert (weight, steps) == (.7, 4)
            torch.testing.assert_close(call.kwargs["observation_residual"],
                                       measurement - action.apply(prior) - stage.innovation_edit / restoration.rms(raw))


def test_degenerate_parallel_edit_uses_the_observed_residual_at_the_exact_dose():
    torch.manual_seed(12)
    residual = torch.randn(3, 256, dtype=torch.complex64)
    residual[-1].zero_()
    parallel = residual * torch.tensor([.1, 0., 0.])[:, None]
    full = parallel + .2j * residual
    edit, matched, fallback = restoration.equal_inphase_edit(full, parallel, residual)
    assert matched.all()
    torch.testing.assert_close(fallback.flatten(), torch.tensor([False, True, False]))
    torch.testing.assert_close(edit[1], .2 * residual[1])
    torch.testing.assert_close(edit[-1], torch.zeros_like(edit[-1]))


@pytest.mark.parametrize("arm", ("tf_real", "tf_complex"))
def test_training_inherits_physics_and_updates_the_new_direction_head(arm):
    torch.manual_seed(627)
    cfg = recipe(arm)
    base = recipe_for(RECIPE, TRIALS[SOLVE_GRAM_RUN]["gram_base"])
    assert cfg["model"] == dict(base["model"], innovation_context=f"time_frequency_{arm[3:]}")
    assert cfg["loss"] == base["loss"] and cfg["optimizer"] == base["optimizer"]
    assert readouts(TF_GAIN_RUN)[-1] == "inphase_equal"
    model = restoration.ObservationGainRestorer(cfg["model"])
    clean, probe = (torch.randn(2, 256, dtype=torch.complex64) for _ in range(2))
    signal = (.83 + .15j) * clean
    noise = .25 * torch.randn(2, 2, 256, dtype=torch.complex64)
    batch = dict(clean=clean, reference=clean, signal=signal, observed=signal[:, None] + noise, noise=noise,
                 causal=torch.tensor([False, True]), action_probe=probe,
                 probe_forward_target=(.83 + .15j) * probe, probe_adjoint_target=(.83 - .15j) * probe)
    with torch.no_grad():
        model.phase[-1].bias[0] = .1
    total, terms = objective(model, batch, cfg["loss"])
    assert total.isfinite() and terms["gain_residual"].isfinite()
    terms["gain_residual"].backward()
    gradient = model.stage.innovation_gain.net[-1].weight.grad
    assert gradient.isfinite().all() and (gradient.flatten(1).abs().amax(-1) > 0).all()
    assert all(p.grad is None for name, p in model.named_parameters() if "innovation_gain" not in name)
