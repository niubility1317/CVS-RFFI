import torch
import pytest

from experiments.pamf_lora_main.shared_relaxedmap_run import SharedRelaxedMapGain
from experiments.pamf_lora_main.shared_fullfusion_run import ActionWithVariance
from experiments.pamf_lora_main.shared_phasetrack_run import SharedPhaseTrackGain
from experiments.pamf_uncertainty_restore.models import weighted_map


class Identity:
    def __call__(self, value):
        return value

    def adjoint(self, value):
        return value


@pytest.mark.parametrize('width', [32, 1024])
def test_relaxation_is_per_packet_and_trains(width):
    torch.manual_seed(7)
    y = torch.randn(2, width * 8, dtype=torch.complex64)
    real, r17 = y * .6, y * .9
    action = ActionWithVariance(Identity(), torch.ones_like(y.real))
    model = SharedRelaxedMapGain(width, anchor_real=True)
    prior = SharedPhaseTrackGain.forward(model, y, real, r17, action)
    mapped = weighted_map(action, y, prior, action.variance, steps=2, initial=prior)
    output = model(y, real, r17, action)
    torch.testing.assert_close(output, prior + torch.sigmoid(torch.tensor(-2.)) * (mapped-prior))
    output.abs().square().mean().backward()
    for parameter in (model.net[-1].weight, model.phase_net[-1].weight, model.relax[-1].weight):
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
        assert parameter.grad.norm() > 0


def test_packet_independence():
    torch.manual_seed(9)
    y = torch.randn(2, 256, dtype=torch.complex64)
    model = SharedRelaxedMapGain(32, anchor_real=True).eval()
    action = ActionWithVariance(Identity(), torch.ones_like(y.real))
    full = model(y, y * .6, y * .9, action)
    first = model(y[:1], y[:1] * .6, y[:1] * .9,
                  ActionWithVariance(Identity(), torch.ones_like(y[:1].real)))
    torch.testing.assert_close(full[:1], first)
