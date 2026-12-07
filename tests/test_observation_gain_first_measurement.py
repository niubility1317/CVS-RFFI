from types import SimpleNamespace

import pytest
import torch

from experiments.pamf_lora_main import observation_gain as gain
from experiments.pamf_lora_main import observation_gain_clean_source as source
from experiments.pamf_lora_main.observation_gain_train import first_measurement_error, objective
from test_observation_gain_joint_dose import config


def test_effort_is_the_actual_signed_and_dosed_first_measurement():
    observed = torch.tensor([[2 + 1j, 4 - 2j]], dtype=torch.complex64)
    direct = torch.tensor([[.2j, .4]], dtype=observed.dtype, requires_grad=True)
    edit = torch.tensor([[-.1j, .2]], dtype=observed.dtype, requires_grad=True)
    dose = torch.tensor([[.4]], requires_grad=True)
    first = SimpleNamespace(noise=direct, innovation_edit=edit, joint_dose=dose)
    peer = (observed - direct.detach() - dose.detach() * edit.detach()).requires_grad_()
    torch.testing.assert_close(first_measurement_error(first, observed, peer, "sample"), torch.zeros(()), atol=1e-13, rtol=0)
    loss = first_measurement_error(first, observed, peer + .1, "sample")
    loss.backward()
    assert all(x.grad is not None and x.grad.abs().sum() > 0. for x in (direct, edit, dose))
    assert peer.grad is None


@pytest.mark.parametrize("geometry", ["sample", "adjoint"])
def test_paired_training_routes_first_measurement_without_old_gain_loss(geometry):
    run = source.FIRST_MEASUREMENT_RUN
    trial = "first_measured_" + geometry
    cfg = config(run, trial)
    parent = config(source.STAGE_MEASUREMENT_RUN, "second_carried")
    assert cfg["model"] == parent["model"] and cfg["optimizer"] == parent["optimizer"]
    assert cfg["loss"] == {**parent["loss"], "gain_residual": 0., "first_measurement": .375,
                           "first_measurement_geometry": geometry}
    model = gain.ObservationGainRestorer(cfg["model"])
    torch.manual_seed(170)
    clean, probe = (torch.randn(2, 256, dtype=torch.complex64) for _ in range(2))
    channel = .91 + .14j
    signal = channel * clean
    noise = .2 * torch.randn(2, 2, 256, dtype=torch.complex64)
    batch = dict(clean=clean, reference=clean, signal=signal, observed=signal[:, None] + noise, noise=noise,
                 causal=torch.tensor([False, True]), action_probe=probe,
                 probe_forward_target=channel * probe, probe_adjoint_target=channel.conjugate() * probe)
    loss, terms = objective(model, batch, cfg["loss"])
    assert "gain_residual" not in terms and bool(terms["first_measurement"].isfinite())
    terms["first_measurement"].backward()
    assert model.stage.direction.bias.grad.norm() > 0.
    assert model.stage.innovation_gain.net[-1].bias.grad.norm() > 0.
    assert bool(loss.isfinite())
