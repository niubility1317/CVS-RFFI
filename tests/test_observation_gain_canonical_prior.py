from types import SimpleNamespace

import pytest
import torch

from experiments.pamf_lora_main import observation_gain as restoration
from experiments.pamf_lora_main.observation_gain_clean_source import (
    CANONICAL_PRIOR_READOUTS, CANONICAL_PRIOR_RUN, PRECISION_GAIN_RUN, TRIALS, readouts, recipe_for,
)
from experiments.pamf_lora_main.observation_gain_train import canonical_prior_error, objective
from test_observation_gain_projected_direction import RECIPE


def recipe(name):
    return recipe_for(RECIPE, TRIALS[CANONICAL_PRIOR_RUN][name])


@pytest.mark.parametrize("length", (256, 8192))
def test_canonical_supervision_uses_internal_states_and_stage_weights(length):
    torch.manual_seed(138)
    ref = torch.randn(2, length, dtype=torch.complex64)
    ref = ref / restoration.rms(ref)
    stages = tuple(SimpleNamespace(trajectory=(None, scale * ref, None)) for scale in (2, 3))
    result = SimpleNamespace(coarse=0.5 * ref, stages=stages)
    torch.testing.assert_close(canonical_prior_error(result, ref), ref.real.new_tensor(.25 * .25 + .25 + .5 * 4))
    stages = tuple(SimpleNamespace(trajectory=(None, ref, None)) for _ in range(2))
    assert canonical_prior_error(SimpleNamespace(coarse=ref, stages=stages), ref).item() == 0.


@pytest.mark.parametrize("length", (256, 8192))
def test_attenuation_cap_reaches_at_most_point_two_in_both_solves(length):
    torch.manual_seed(139)
    cfg = recipe("canonical_prior")
    model = restoration.ObservationGainRestorer(cfg["model"]).eval()
    raw = torch.randn(2, length, dtype=torch.complex64) * .023
    with torch.no_grad():
        model.phase[-1].bias[0] = .15
        model.precision_gain.net[-1].bias.fill_(30)
        full = model._restore(raw, capture=True)
        fixed = model._restore(raw, solve_gain_mode="fixed_precision_gain", capture=True)
        disabled = model._restore(raw, solve_gain_mode="off", capture=True)
    for a, b in zip(full.stages, fixed.stages, strict=True):
        assert .19 < a.precision_gain.fraction.min() <= a.precision_gain.fraction.max() <= .200001
        torch.testing.assert_close(a.precision_gain.fraction, b.precision_gain.fraction)
    assert disabled.restored.shape == raw.shape
    assert all(stage.precision_gain is None for stage in disabled.stages)


def test_source_weight_is_only_recipe_difference_and_routes_auxiliary_gradients():
    torch.manual_seed(140)
    control, variant = recipe("bounded_control"), recipe("canonical_prior")
    previous = recipe_for(RECIPE, TRIALS[PRECISION_GAIN_RUN]["directional"])
    assert control["optimizer"] == variant["optimizer"] == previous["optimizer"]
    assert control["model"] == variant["model"] == dict(previous["model"], precision_gain_limit=.25)
    assert variant["loss"] == dict(control["loss"], canonical_prior=.75)
    assert control["loss"] == dict(previous["loss"], canonical_prior=0.)
    assert readouts(CANONICAL_PRIOR_RUN) == readouts(PRECISION_GAIN_RUN) + CANONICAL_PRIOR_READOUTS
    model = restoration.ObservationGainRestorer(variant["model"])
    clean, probe = (torch.randn(2, 256, dtype=torch.complex64) for _ in range(2))
    signal = (.83 + .15j) * clean
    noise = .25 * torch.randn(2, 2, 256, dtype=torch.complex64)
    batch = dict(clean=clean, reference=clean, signal=signal, observed=signal[:, None] + noise, noise=noise,
                 causal=torch.tensor([False, True]), action_probe=probe,
                 probe_forward_target=(.83 + .15j) * probe, probe_adjoint_target=(.83 - .15j) * probe)
    total, terms = objective(model, batch, variant["loss"])
    assert total.isfinite()
    baseline, without = objective(model, batch, control["loss"])
    assert "canonical_prior" not in without
    torch.testing.assert_close(total - baseline, .75 * terms["canonical_prior"])
    terms["canonical_prior"].backward()
    assert model.stage.prior.weight.grad.isfinite().all() and model.stage.prior.weight.grad.abs().max() > 0
    assert any(p.grad is not None and p.grad.abs().max() > 0 for p in model.coarse.parameters())
