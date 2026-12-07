from unittest.mock import patch

import pytest
import torch

from experiments.pamf_lora_main import observation_gain as gain
from experiments.pamf_lora_main import observation_gain_clean_source as source
from experiments.pamf_lora_main.observation_gain_train import objective
from test_observation_gain_projected_direction import RECIPE


def config(arm):
    return source.recipe_for(RECIPE, source.TRIALS[source.PAIRED_INNOVATION_RUN][arm])


@pytest.mark.parametrize("length", (256, 8192))
def test_peer_supervision_uses_receiver_coordinates_without_entering_either_solve(length):
    torch.manual_seed(153)
    model = gain.ObservationGainRestorer(config("peer_calibration")["model"])
    iq = (.028 * torch.randn(1, length, dtype=torch.complex64)).requires_grad_()
    peer = (.81 * iq.detach() + .004 * torch.randn_like(iq)).requires_grad_()
    head = model.stage.innovation_gain
    with torch.no_grad():
        model.coarse.net[-1].bias.fill_(.3)
        head.net[-1].bias.fill_(-.3)
    with patch.object(head, "forward", wraps=head.forward) as calls:
        calibrated = model._restore(iq, capture=True, gain_residual_target=peer,
                                    gain_residual_space="paired_observation")
        assert calls.call_count == 4
        losses = []
        for actual, auxiliary in zip(calls.call_args_list[::2], calls.call_args_list[1::2], strict=True):
            measurement, residual = auxiliary.args
            assert not measurement.requires_grad and not residual.requires_grad
            torch.testing.assert_close(measurement, actual.args[0])
            torch.testing.assert_close(residual, actual.args[1])
            target = peer.detach() / gain.rms(iq.detach()) - measurement
            losses.append((gain.power(head(measurement, residual) - target)
                           / gain.power(residual).clamp_min(.01)).mean())
        torch.testing.assert_close(calibrated.gain_residual_error, torch.stack(losses).mean())
    calibrated.gain_residual_error.backward()
    assert iq.grad is None and peer.grad is None
    assert head.net[-1].weight.grad.norm() > 0.
    assert all(parameter.grad is None for name, parameter in model.named_parameters() if "innovation_gain" not in name)

    with torch.no_grad():
        ordinary = model._restore(iq, capture=True)
        off = model._restore(iq, capture=True, solve_gain_mode="off")
        fixed = model._restore(iq, capture=True, solve_gain_mode="fixed_rms")
        assert ordinary.restored.shape == off.restored.shape == fixed.restored.shape == iq.shape
        torch.testing.assert_close(calibrated.restored, ordinary.restored, atol=0, rtol=0)
        torch.testing.assert_close(ordinary.stages[0].trajectory[0], off.stages[0].trajectory[0])
        assert not torch.allclose(ordinary.stages[0].trajectory[2], off.stages[0].trajectory[2])
        assert not torch.allclose(ordinary.stages[1].trajectory[0], off.stages[1].trajectory[0])
        torch.testing.assert_close(gain.power(ordinary.stages[0].innovation_edit),
                                   gain.power(fixed.stages[0].innovation_edit))
        assert all(stage.innovation_edit is None for stage in off.stages)


def test_objective_pairs_only_views_of_the_same_packet_and_keeps_clean_calibration():
    torch.manual_seed(153)
    candidate = config("peer_calibration")
    control = config("clean_calibration")
    assert control == {**candidate, "loss": {**candidate["loss"], "gain_residual_peer": False}}
    model = gain.ObservationGainRestorer(candidate["model"])
    clean, probe = (torch.randn(2, 256, dtype=torch.complex64) for _ in range(2))
    signal = (.81 + .12j) * clean
    noise = .15 * torch.randn(2, 2, 256, dtype=torch.complex64)
    observed = signal[:, None] + noise
    batch = dict(clean=clean, reference=clean, signal=signal, observed=observed, noise=noise,
                 causal=torch.tensor([False, True]), action_probe=probe,
                 probe_forward_target=(.81 + .12j) * probe, probe_adjoint_target=(.81 - .12j) * probe)
    for cfg in (candidate, control):
        with patch.object(model, "_restore", wraps=model._restore) as restore:
            loss, costs = objective(model, batch, cfg["loss"])
        practical, identity = restore.call_args_list
        torch.testing.assert_close(practical.args[0], observed.flatten(0, 1))
        if cfg is candidate:
            torch.testing.assert_close(practical.kwargs["gain_residual_target"], observed[:, [1, 0]].flatten(0, 1))
        else:
            assert "gain_residual_target" not in practical.kwargs
        torch.testing.assert_close(identity.kwargs["gain_residual_target"], clean)
        assert loss.isfinite() and costs["gain_residual"].isfinite()
        loss.backward()
        assert model.stage.innovation_gain.net[-1].bias.grad.isfinite().all()
        model.zero_grad(set_to_none=True)
    with pytest.raises(ValueError, match="source observation"):
        model._restore(clean, gain_residual_space="paired_observation")
