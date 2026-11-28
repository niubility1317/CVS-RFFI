import pytest
import torch

from experiments.pamf_lora_main.shared_scaledfrequency_run import SharedScaledFrequencyGain
from experiments.pamf_lora_main.shared_fullfusion_run import ActionWithVariance
from experiments.pamf_lora_main.shared_phasetrack_run import SharedPhaseTrackGain
from experiments.pamf_uncertainty_restore.models import weighted_map


class Identity:
    def __call__(self, value):
        return value

    def adjoint(self, value):
        return value


@pytest.mark.parametrize('width,dilation', [(32, 1), (1024, 32)])
def test_equal_normalized_frequency_step_and_gradients(width, dilation):
    torch.manual_seed(23)
    y = torch.randn(2, 8 * width, dtype=torch.complex64)
    action = ActionWithVariance(Identity(), torch.ones_like(y.real))
    model = SharedScaledFrequencyGain(width, anchor_real=True)
    assert model.relax[0].dilation == (dilation,)
    assert model.relax[-1].dilation == (dilation,)
    assert dilation / y.shape[-1] == 1 / 256
    prior = SharedPhaseTrackGain.forward(model, y, .6*y, .9*y, action)
    mapped = weighted_map(action, y, prior, action.variance, steps=2, initial=prior)
    output = model(y, .6*y, .9*y, action)
    torch.testing.assert_close(output, prior + torch.sigmoid(torch.tensor(-2.))*(mapped-prior), atol=1e-6, rtol=1e-5)
    output.abs().square().mean().backward()
    for p in (model.net[-1].weight, model.phase_net[-1].weight, model.relax[-1].weight):
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.norm() > 0


def test_unsupported_packet_length_fails():
    with pytest.raises(ValueError):
        SharedScaledFrequencyGain(33, anchor_real=True)
