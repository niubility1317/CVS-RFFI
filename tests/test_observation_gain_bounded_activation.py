import pytest
import torch

from experiments.pamf_lora_main import observation_gain as gain
from experiments.pamf_lora_main.observation_gain_clean_source import (
    BOUNDED_ACTIVATION_RUN, CANONICAL_PRIOR_RUN, TRIALS, readouts, recipe_for,
)
from experiments.pamf_lora_main.observation_gain_train import objective
from test_observation_gain_projected_direction import RECIPE


def config(arm):
    return recipe_for(RECIPE, TRIALS[BOUNDED_ACTIVATION_RUN][arm])


@pytest.mark.parametrize("mode", ("radial", "cartesian"))
def test_disk_bounded_activation_remains_finite_at_complex_tanh_poles(mode):
    logits = torch.tensor([0j, 1e-7 - 1e-7j, 1e-6 + torch.pi / 2 * 1j, -.1 - 3 * torch.pi / 2 * 1j, 80 + 90j],
                          dtype=torch.complex64, requires_grad=True)
    changed = gain.PRIOR_ACTIVATIONS[mode](logits)
    assert (logits.tanh().abs() > 1e4).any()
    assert changed.isfinite().all() and changed.abs().max() <= 1.000001
    changed.real.sum().backward()
    assert logits.grad.isfinite().all()
    assert changed[0] == 0.
    assert logits.grad[0].abs() > 0


@pytest.mark.parametrize("length", (256, 8192))
def test_bounded_prior_is_actual_forward_and_legacy_checkpoint_contract_holds(length):
    torch.manual_seed(142)
    raw = .023 * torch.randn(2, length, dtype=torch.complex64)
    previous = recipe_for(RECIPE, TRIALS[CANONICAL_PRIOR_RUN]["canonical_prior"])
    legacy = gain.ObservationGainRestorer(previous["model"]).eval()
    with torch.no_grad():
        legacy.stage.prior.bias.copy_(torch.tensor([.07, 1.5]))
        old = legacy._restore(raw, capture=True)
        assert ((old.stages[0].trajectory[1] - old.coarse).abs() > .24 * gain.rms(raw)).all()
        for mode in ("radial", "cartesian"):
            cfg = config(mode)
            model = gain.ObservationGainRestorer(cfg["model"]).eval()
            model.load_state_dict(legacy.state_dict(), strict=True)
            assert cfg["model"] == dict(previous["model"], prior_activation=mode)
            assert cfg["loss"] == previous["loss"] and cfg["optimizer"] == previous["optimizer"]
            result = model._restore(raw, capture=True)
            state = result.coarse
            for stage in result.stages:
                _, prior, after = stage.trajectory
                peak = (prior - state).abs().amax(-1, keepdim=True)
                assert (peak <= .24001 * gain.rms(raw)).all()
                assert (peak > .15 * gain.rms(raw)).all()
                state = after
            assert not torch.allclose(result.restored, old.restored)
    assert readouts(BOUNDED_ACTIVATION_RUN) == readouts(CANONICAL_PRIOR_RUN)


@pytest.mark.parametrize("mode", ("radial", "cartesian"))
def test_source_objective_trains_a_stable_phase_branch(mode):
    torch.manual_seed(143)
    cfg = config(mode)
    model = gain.ObservationGainRestorer(cfg["model"])
    clean, probe = (torch.randn(2, 256, dtype=torch.complex64) for _ in range(2))
    signal = (.83 + .15j) * clean
    noise = .25 * torch.randn(2, 2, 256, dtype=torch.complex64)
    batch = dict(clean=clean, reference=clean, signal=signal, observed=signal[:, None] + noise, noise=noise,
                 causal=torch.tensor([False, True]), action_probe=probe,
                 probe_forward_target=(.83 + .15j) * probe, probe_adjoint_target=(.83 - .15j) * probe)
    total, losses = objective(model, batch, cfg["loss"])
    assert total.isfinite() and losses["canonical_prior"] > 0.
    total.backward()
    assert model.stage.prior.weight.grad.isfinite().all() and model.stage.prior.weight.grad.abs().max() > 0.
