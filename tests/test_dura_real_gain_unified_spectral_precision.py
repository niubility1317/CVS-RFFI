import pytest
import torch

from experiments.pamf_action_restore.models import SCALE
from experiments.pamf_lora_main.dura_real_gain_unified_spectral_precision import (
    SpectralPrecision,
    SpectralPriorFusion,
    spectral_increment,
    spectral_weighted_map,
)
from experiments.pamf_uncertainty_restore.models import weighted_map


class Identity:
    def __call__(self, waveform):
        return waveform

    adjoint = __call__


def test_spectral_prior_precision_retains_likelihood_and_is_neutral_at_unit_weight():
    torch.manual_seed(8)
    action = Identity()
    observed, proposal, initial = torch.randn(3, 2, 64, dtype=torch.complex64)
    variance = torch.full_like(observed.real, .024)
    neutral = torch.zeros_like(variance)
    actual = spectral_weighted_map(action,observed,proposal,variance.reciprocal(),neutral,initial)
    expected = weighted_map(action,observed,proposal,variance,steps=2,initial=initial)
    torch.testing.assert_close(actual,expected,rtol=0,atol=0)

    weights = neutral.clone()
    weights[:, :32] = .75
    data_precision, prior_precision = variance.reciprocal(), (1 + weights)/(SCALE**2)
    modes = (data_precision*torch.fft.fft(observed) + prior_precision*torch.fft.fft(proposal))
    expected = torch.fft.ifft(modes/(data_precision + prior_precision))
    actual = spectral_weighted_map(action,observed,proposal,data_precision,weights,initial)
    torch.testing.assert_close(actual,expected)


@pytest.mark.parametrize('width', (256, 8192))
def test_native_head_starts_neutral_and_learns_positive_spectral_changes(width):
    torch.manual_seed(10)
    observed, local, innovation = torch.randn(3, 2, width, dtype=torch.complex64)
    head = SpectralPrecision()
    gain, precision = head(observed,local,innovation)
    torch.testing.assert_close(local + spectral_increment(local,gain),local,rtol=0,atol=0)
    assert torch.count_nonzero(precision) == 0
    (gain.mean() + precision.mean()).backward()
    assert head.network[-1].bias.grad.abs().gt(0).all()
    with torch.no_grad():
        head.network[-1].bias.copy_(torch.tensor([50., -50.]))
    gain, precision = head(observed,local,innovation)
    assert (1 + gain).ge(.9).all() and (1 + gain).le(1.1).all()
    assert (1 + precision).ge(.5).all() and (1 + precision).le(2.).all()


@pytest.mark.parametrize('received', (torch.zeros(1,8192),torch.zeros(1,2,8192),torch.zeros(1,2,256).double()))
def test_refuses_non_native_shape_or_dtype(received):
    model = SpectralPriorFusion(torch.nn.Module())
    with pytest.raises(ValueError,match='Expected native|Expected the registered native'):
        model(received)
