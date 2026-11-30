import pytest
import torch

from experiments.cric_dura_comparison.io import write
from experiments.pamf_action_restore.operators import Action, real_dot
from experiments.pamf_lora_main import shared_gain_subspace_score as scorer
from experiments.pamf_lora_main import shared_spectral_precision as precision


def action_for(wave):
    kernel = torch.tensor([[1., .15-.07j]], dtype=wave.dtype).expand(len(wave), -1)
    return Action(kernel, torch.ones_like(wave), torch.full_like(wave, .12j))


def test_precision_is_positive_real_self_adjoint_with_separate_directions():
    random = torch.Generator().manual_seed(17)
    base = torch.randn((2, 256), dtype=torch.complex64, generator=random)
    other = torch.randn((2, 256), dtype=torch.complex64, generator=random)
    phase = torch.angle(precision.spectrum(base, 256))
    axis = torch.polar(torch.ones_like(phase), phase)
    gains = torch.stack((torch.full((2, 256), .25), torch.full((2, 256), 4.)), dim=1)
    transform = lambda x: precision.apply_precision(x, axis, gains)
    torch.testing.assert_close(real_dot(base, transform(other)), real_dot(transform(base), other), atol=2e-5, rtol=2e-5)
    assert (real_dot(base, transform(base)) > 0).all()
    radial = torch.fft.ifft(axis, norm='ortho').flatten(-2)
    torch.testing.assert_close(transform(radial), .25*radial, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(transform(1j*radial), 4j*radial, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize('length', (8192, 256))
def test_native_io_anchor_initialization_and_learnable_precision(length):
    random = torch.Generator().manual_seed(27)
    observed = torch.randn((2, length), dtype=torch.complex64, generator=random)
    anchor = .9*observed
    action = action_for(anchor)
    variance = torch.full((2,), .2)

    def prepare(current):
        return anchor, current, .75*current, action, variance, None

    terms = precision.encode(observed, prepare)
    model = precision.SpectralPrecision()
    output = model(*terms)
    assert output.dtype == observed.dtype and output.shape == observed.shape
    assert torch.equal(output, anchor)
    (output-observed).abs().square().mean().backward()
    assert model.net[-1].weight.grad.abs().sum() > 0
    with torch.no_grad():
        model.net[-1].bias[:] = torch.tensor([.2, -.35])
        output = model(*terms)
    assert not torch.equal(output, anchor)
    rms = lambda x: x.abs().square().mean(-1).sqrt()
    assert (rms(output-anchor) <= precision.CAP*rms(anchor)+1e-6).all()


def test_scoring_rejects_unfrozen_native_predictions(tmp_path):
    write(tmp_path/'state.json', dict(status='RUNNING', run_id=precision.RUN, target_truth_read=False))
    with pytest.raises(ValueError, match='Both blind matrices must freeze'):
        scorer.frozen_pair(tmp_path, precision.PANEL)


def test_lora_alternative_is_already_in_observation_coordinates():
    random = torch.Generator().manual_seed(31)
    anchor = torch.randn((2, 8192), dtype=torch.complex64, generator=random)
    observed = .8*anchor
    other = .5*observed
    scale = torch.full((len(anchor), 1), 3.)
    action = action_for(anchor)
    variance = torch.full((len(anchor),), .2)

    unscaled = precision.encode(observed, lambda packet: (anchor, packet, other, action, variance, None))
    scaled = precision.encode(observed*scale,
        lambda packet: (anchor*scale, packet/scale, other, action, variance, scale))
    torch.testing.assert_close(scaled[5], unscaled[5], atol=1e-6, rtol=1e-6)
