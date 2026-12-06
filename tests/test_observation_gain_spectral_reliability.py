from unittest.mock import patch

import pytest
import torch

from experiments.pamf_lora_main import observation_gain as restoration
from experiments.pamf_lora_main.observation_gain_clean_source import (
    OPERATOR_PROBE_RUN, SPECTRAL_RELIABILITY_RUN, TRIALS, recipe_for,
)
from experiments.pamf_lora_main.observation_gain_train import objective
from experiments.pamf_lora_main.shared_iq_restorer import apply_precision, observation_precision
from test_observation_gain_projected_direction import RECIPE


def recipe(arm):
    return recipe_for(RECIPE, TRIALS[SPECTRAL_RELIABILITY_RUN][arm])


def test_only_supervised_spectrum_differs_between_variants():
    base = recipe_for(RECIPE, TRIALS[OPERATOR_PROBE_RUN]["forward_adjoint"])
    for arm, target in (("injected_band", "injected"), ("remaining_band", "remaining")):
        cfg = recipe(arm)
        assert cfg["model"].pop("band_reliability") is True
        assert cfg["loss"].pop("band_precision_target") == target
        assert cfg["loss"].pop("band_precision") == .25
        assert cfg == base


@pytest.mark.parametrize("length", (256, 8192))
def test_band_weights_keep_mean_precision_and_are_used_by_both_solver_stages(length):
    cfg = recipe("injected_band")["model"]
    model = restoration.ObservationGainRestorer(cfg)
    received = torch.randn(2, length, dtype=torch.complex64)
    samples = torch.arange(length)
    received[0] += .7 * torch.polar(torch.ones_like(samples, dtype=torch.float32), samples * .2)
    normalized = received / restoration.rms(received)
    base = observation_precision(normalized, **cfg["precision"])
    zeros = torch.zeros_like(normalized)
    with torch.no_grad():
        initial, _ = model.band_reliability(normalized, zeros, zeros, base)
        torch.testing.assert_close(initial, base)
        model.band_reliability.net[0].weight.fill_(.3)
        model.band_reliability.net[-1].weight.fill_(.7)
        with patch.object(restoration, "proximal", wraps=restoration.proximal) as solve:
            output = model._restore(received)
        assert solve.call_count == 2 and output.restored.shape == received.shape
        for call in solve.call_args_list:
            weight = call.args[-1]
            assert torch.isfinite(weight).all() and (weight > 0).all()
            torch.testing.assert_close(weight.mean(-1), torch.ones(len(received)))
            assert not torch.allclose(weight, base)
            energy = (received.conj() * apply_precision(received, weight)).real.sum(-1)
            assert (energy > 0).all()


@pytest.mark.parametrize("arm", ("injected_band", "remaining_band"))
def test_spectral_reliability_trains_on_source_only_and_freezes_with_the_model(arm):
    cfg = recipe(arm)
    model = restoration.ObservationGainRestorer(cfg["model"])
    clean, probe = (torch.randn(2, 256, dtype=torch.complex64) for _ in range(2))
    noise = .12 * torch.randn(2, 2, 256, dtype=torch.complex64)
    batch = dict(clean=clean, reference=clean, signal=clean, observed=clean[:, None] + noise, noise=noise,
                 causal=torch.tensor([False, True]), action_probe=probe,
                 probe_forward_target=probe, probe_adjoint_target=probe)
    total, losses = objective(model, batch, cfg["loss"])
    loss = losses["band_precision"]
    assert torch.isfinite(total) and torch.isfinite(loss)
    loss.backward()
    gradients = model.band_reliability.net[-1].weight.grad
    assert torch.isfinite(gradients).all() and gradients.abs().max() > 0
    restored = restoration.ObservationGainRestorer(cfg["model"])
    restored.load_state_dict(model.state_dict(), strict=True)
    with torch.no_grad():
        torch.testing.assert_close(restored(clean), model(clean), atol=0, rtol=0)
