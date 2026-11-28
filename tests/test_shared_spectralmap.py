import pytest
import torch

from experiments.pamf_lora_main.shared_spectralmap_run import SharedSpectralMapGain
from experiments.pamf_lora_main.shared_fullfusion_run import ActionWithVariance
from experiments.pamf_lora_main.shared_phasetrack_run import SharedPhaseTrackGain
from experiments.pamf_uncertainty_restore.models import weighted_map


class Identity:
    def __call__(self, value):
        return value

    def adjoint(self, value):
        return value


@pytest.mark.parametrize('width', [32, 1024])
def test_initial_spectral_relaxation_and_gradients(width):
    torch.manual_seed(13)
    y = torch.randn(2, width * 8, dtype=torch.complex64)
    real, r17 = y * .6, y * .9
    action = ActionWithVariance(Identity(), torch.ones_like(y.real))
    model = SharedSpectralMapGain(width, anchor_real=True)
    prior = SharedPhaseTrackGain.forward(model, y, real, r17, action)
    mapped = weighted_map(action, y, prior, action.variance, steps=2, initial=prior)
    actual = model(y, real, r17, action)
    expected = prior + torch.sigmoid(torch.tensor(-2.)) * (mapped-prior)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
    actual.abs().square().mean().backward()
    for parameter in (model.net[-1].weight, model.phase_net[-1].weight, model.relax[-1].weight):
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
        assert parameter.grad.norm() > 0


def test_one_packet_does_not_change_another():
    torch.manual_seed(17)
    y = torch.randn(2, 256, dtype=torch.complex64)
    model = SharedSpectralMapGain(32, anchor_real=True).eval()
    out = model(y, .6*y, .9*y, ActionWithVariance(Identity(), torch.ones_like(y.real)))
    single = model(y[:1], .6*y[:1], .9*y[:1],
                   ActionWithVariance(Identity(), torch.ones_like(y[:1].real)))
    torch.testing.assert_close(out[:1], single)
