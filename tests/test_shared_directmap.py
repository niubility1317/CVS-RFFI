import torch
import pytest

from experiments.pamf_lora_main.shared_directmap_run import SharedDirectMapGain
from experiments.pamf_lora_main.shared_fullfusion_run import ActionWithVariance
from experiments.pamf_lora_main.shared_phasetrack_run import SharedPhaseTrackGain
from experiments.pamf_uncertainty_restore.models import weighted_map


class Identity:
    def __call__(self, value):
        return value

    def adjoint(self, value):
        return value


@pytest.mark.parametrize('width', [32, 1024])
def test_direct_map_is_shared_physical_solve_and_learns(width):
    torch.manual_seed(3)
    y = torch.randn(2, width * 8, dtype=torch.complex64)
    real, r17 = y * .8, y * .9
    action = ActionWithVariance(Identity(), torch.ones_like(y.real))
    model = SharedDirectMapGain(width, anchor_real=True)
    prior = SharedPhaseTrackGain.forward(model, y, real, r17, action)
    actual = model(y, real, r17, action)
    expected = weighted_map(action, y, prior, action.variance, steps=2, initial=prior)
    torch.testing.assert_close(actual, expected)
    actual.abs().square().mean().backward()
    for parameter in (model.net[-1].weight, model.phase_net[-1].weight):
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
        assert parameter.grad.norm() > 0


def test_rejects_non_native_packet_shape():
    model = SharedDirectMapGain(32, anchor_real=False)
    z = torch.ones(1, 255, dtype=torch.complex64)
    with pytest.raises(ValueError):
        model(z, z, z, ActionWithVariance(Identity(), torch.ones_like(z.real)))
