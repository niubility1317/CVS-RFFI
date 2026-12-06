from unittest.mock import patch

import pytest
import torch

from experiments.pamf_lora_main import observation_gain as gain
from experiments.pamf_lora_main.observation_gain_clean_source import (
    PRECISION_GAIN_RUN, RECEIVER_CONTEXT_RUN, TRIALS, readouts, recipe_for,
)
from experiments.pamf_lora_main.observation_gain_train import objective
from experiments.pamf_lora_main.shared_iq_restorer import apply_precision
from test_observation_gain_projected_direction import RECIPE


def recipe(mode):
    return recipe_for(RECIPE, TRIALS[PRECISION_GAIN_RUN][mode])


@pytest.mark.parametrize("length", (256, 8192))
def test_nuisance_elimination_and_same_template_dose(length):
    torch.manual_seed(134)
    s, r, u, v = (torch.randn(3, length, dtype=torch.complex128) for _ in range(4))
    s[1].zero_()
    u[2].zero_()
    w = 1 + .3 * torch.cos(torch.linspace(0., 6.28, length, dtype=s.real.dtype))
    geometry = gain.remaining_precision(s, r, u, w)
    gamma = torch.full_like(geometry.energy, 3.)
    wd = geometry.operator(gamma, "directional")
    ws = geometry.operator(gamma, "scalar")
    inv_w = w.reciprocal()
    q = apply_precision(geometry.weighted_template, inv_w)
    expected_wq = apply_precision(q, ws)
    torch.testing.assert_close(wd(q), expected_wq)
    torch.testing.assert_close(wd(s), apply_precision(s, w))
    torch.testing.assert_close(wd(r)[2], apply_precision(r, w)[2])
    torch.testing.assert_close(gain.packet_inner(v, wd(r)).real, gain.packet_inner(wd(v), r).real)
    wave_energy = gain.packet_inner(v, apply_precision(v, w)).real
    coupled_energy = gain.packet_inner(v, wd(v)).real
    assert ((coupled_energy >= wave_energy / 4.) & (coupled_energy <= wave_energy)).all()
    b = gamma * geometry.innovation_projection / (1. + gamma * geometry.energy)
    reduced = r - b * q
    minimum = gain.packet_inner(reduced, apply_precision(reduced, w)).real + b.square() / gamma
    torch.testing.assert_close(gain.packet_inner(r, wd(r)).real, minimum)
    torch.testing.assert_close(geometry.operator(torch.zeros_like(gamma), "directional")(r), apply_precision(r, w))
    rotated = gain.remaining_precision(1j * s, 1j * r, 1j * u, w)
    torch.testing.assert_close(rotated.features, geometry.features)
    torch.testing.assert_close(rotated.operator(gamma, "directional")(1j * v), 1j * wd(v))


@pytest.mark.parametrize("length", (256, 8192))
def test_two_stage_update_observes_the_changed_previous_state(length):
    torch.manual_seed(41)
    model = gain.ObservationGainRestorer(recipe("directional")["model"])
    raw = .023 * torch.randn(2, length, dtype=torch.complex64)
    with torch.no_grad():
        model.phase[-1].bias[0] = .15
        model.precision_gain.net[-1].bias.fill_(1.)
        with patch.object(gain, "proximal", wraps=gain.proximal) as cg:
            active = model._restore(raw, capture=True)
        assert cg.call_count == 2
        for call in cg.call_args_list:
            p, measurement, action, weight, steps, precision = call.args
            assert (weight, steps) == (.7, 4) and callable(precision)
            torch.testing.assert_close(call.kwargs["observation_residual"], measurement - action.apply(p))
        off = model._restore(raw, solve_gain_mode="off", capture=True)
        fixed = model._restore(raw, solve_gain_mode="fixed_precision_gain", capture=True)
        scalar = model._restore(raw, solve_gain_mode="other_precision_geometry", capture=True)
        assert all(stage.precision_gain is None for stage in off.stages)
        assert not torch.allclose(active.stages[1].trajectory[0], off.stages[1].trajectory[0], atol=1e-7, rtol=0)
        assert not torch.allclose(active.restored, scalar.restored, atol=1e-7, rtol=0)
        torch.testing.assert_close(active.stages[0].precision_gain.fraction, scalar.stages[0].precision_gain.fraction)
        torch.testing.assert_close(fixed.stages[1].precision_gain.gamma, torch.full((2, 1), .25))
        torch.testing.assert_close(model(4 * raw) / 4, active.restored, atol=2e-7, rtol=1e-4)
        assert model(raw).shape == raw.shape


@pytest.mark.parametrize("mode", ("directional", "scalar"))
def test_registered_objective_uses_cg_and_auxiliary_gradients(mode):
    torch.manual_seed(42)
    cfg = recipe(mode)
    reference = recipe_for(RECIPE, TRIALS[RECEIVER_CONTEXT_RUN]["receiver_coherent"])
    assert cfg["optimizer"] == reference["optimizer"]
    assert cfg["model"]["precision_gain"] == mode
    assert cfg["loss"] == dict(reference["loss"], gain_residual_space="solve_direct", precision_calibration=.25)
    model = gain.ObservationGainRestorer(cfg["model"])
    assert model.stage.innovation_gain is None
    clean, probe = (torch.randn(2, 256, dtype=torch.complex64) for _ in range(2))
    signal = (.83 + .15j) * clean
    noise = .28 * torch.randn(2, 2, 256, dtype=torch.complex64)
    batch = dict(clean=clean, reference=clean, signal=signal, observed=signal[:, None] + noise, noise=noise,
                 causal=torch.tensor([False, True]), action_probe=probe,
                 probe_forward_target=(.83 + .15j) * probe, probe_adjoint_target=(.83 - .15j) * probe)
    total, terms = objective(model, batch, cfg["loss"])
    assert total.isfinite() and terms["gain_residual"].isfinite()
    weight = model.precision_gain.net[-1].bias
    assert torch.autograd.grad(terms["reconstruction"], weight, retain_graph=True)[0].abs().item() > 0.
    terms["precision_calibration"].backward()
    assert weight.grad.isfinite().all() and weight.grad.abs().item() > 0.
    assert all(p.grad is None for name, p in model.named_parameters() if not name.startswith("precision_gain."))
    assert readouts(PRECISION_GAIN_RUN)[-3:] == ("solve_gain_off", "fixed_precision_gain", "other_precision_geometry")
    with pytest.raises(ValueError, match="Invalid precision"):
        model._restore(clean, solve_gain_mode="fixed_rms")
