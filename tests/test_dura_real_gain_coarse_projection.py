import pytest
import torch

from experiments.pamf_lora_main.dura_real_gain_coarse_projection import (
    GAIN_LIMIT,
    ProjectedCoarseRecovery,
    projection_loss,
    source_projection_target,
)
from experiments.pamf_restoration.models import complex_iq, pair


class IdentityAction:
    def __call__(self, wave):
        return wave

    adjoint = __call__


@pytest.mark.parametrize('width', [256, 8192])
def test_coarse_gain_is_initialized_to_identity_and_retains_spectral_phase(width):
    model = ProjectedCoarseRecovery(torch.nn.Identity(), 'posterior')
    rng = torch.Generator().manual_seed(5)
    coarse = torch.randn(2, width, dtype=torch.complex64, generator=rng)
    trust = torch.tensor([0., 1.35])[:, None, None]
    inputs = (1.1 * coarse, pair(coarse), .9 * coarse, IdentityAction(), trust)
    initial, _ = model.condition_coarse(*inputs, trace=False)
    torch.testing.assert_close(initial, pair(coarse), atol=0., rtol=0.)

    with torch.no_grad():
        model.coarse_gain[-1].bias.fill_(30.)
        result, _ = model.condition_coarse(*inputs, trace=False)
    expected = torch.stack((coarse[0], (1. + GAIN_LIMIT) * coarse[1]))
    torch.testing.assert_close(complex_iq(result), expected, atol=2e-6, rtol=1e-6)


def test_projection_supervises_signed_practical_gain_and_preserves_clean():
    rng = torch.Generator().manual_seed(7)
    coarse = torch.randn(6, 1, 256, dtype=torch.complex64, generator=rng)
    reference = torch.fft.fft(coarse, norm='ortho')
    power = reference.abs().square().reshape(6, 1, 32, 8).mean(-1)
    scales = torch.tensor([1.1, 1.1, .9, .9, 1.2, .8])[:, None]
    clean = scales * coarse[:, 0]
    target, weights = source_projection_target(reference, power, clean, batch=2)
    expected = torch.tensor([.5, .5, -.5, -.5, 0., 0.])[:, None, None].expand_as(target)
    torch.testing.assert_close(target, expected, atol=3e-6, rtol=1e-6)
    torch.testing.assert_close(weights.sum(-1), torch.ones(6, 1))
    gain = torch.zeros_like(target, requires_grad=True)
    projection_loss(reference, power, gain, clean, batch=2).backward()
    assert (gain.grad[:2] < 0.).all() and (gain.grad[2:4] > 0.).all()
    assert (gain.grad[4:] == 0.).all()
