from types import SimpleNamespace

import pytest
import torch
from torch import nn

from experiments.pamf_lora_main import dura_real_gain_observed_noise as noise
from experiments.pamf_lora_main import dura_real_gain_observed_noise_run as run
from experiments.pamf_restoration.models import pair


class IdentityAction:
    def __call__(self, wave):
        return wave

    adjoint = __call__


class Linear(nn.Module):
    def forward(self, value):
        return value * .7


class FixedGain(Linear):
    def forward(self, value):
        return super().forward(value), None


class EstimatedIdentity(nn.Module):
    def forward(self, received, coarse, **kwargs):
        return IdentityAction(), torch.full_like(received[:, 0, 0], .25)


class ZeroPrior(nn.Module):
    def forward(self, value):
        return torch.zeros_like(value[:, :2])


def example_model(anchor):
    physical = SimpleNamespace(coarse=Linear(), estimator=EstimatedIdentity(), scale_exponent=1.,
                               variance_from_minimum=1e-5, priors=nn.ModuleList(ZeroPrior() for _ in range(3)))
    original = nn.Module()
    original.packet = FixedGain()
    original.physical = physical
    return noise.ObservedNoiseRecovery(original, anchor).eval()


@pytest.mark.parametrize('length', [256, 8192])
def test_complex_stft_round_trip_and_orthogonal_projection(length):
    torch.manual_seed(10)
    wave = torch.randn(2, length, dtype=torch.complex64)
    reference = torch.randn_like(wave)
    window = torch.hann_window(noise.FFT_SIZE)
    x, r = (noise.analysis(x, window) for x in (wave, reference))
    torch.testing.assert_close(noise.synthesis(x, window, length), wave, atol=5e-7, rtol=1e-5)
    difference = noise.orthogonal_to(x, r)
    inner = (noise.bands(difference) * noise.bands(r).conj()).sum(2)
    torch.testing.assert_close(inner, torch.zeros_like(inner), rtol=0, atol=5e-6)


@pytest.mark.parametrize('anchor,length', [('real_gain', 8192), ('posterior', 256)])
def test_native_paths_protect_the_unedited_anchor(anchor, length):
    torch.manual_seed(31)
    model = example_model(anchor)
    raw = torch.randn(2, length, dtype=torch.complex64)
    native = raw if anchor == 'real_gain' else pair(raw)
    model.clean_limit.fill_(100.)
    restored, local, unedited, edit = model(native, return_parts=True)
    assert restored.shape == native.shape and restored.dtype == native.dtype
    torch.testing.assert_close(restored, unedited, rtol=0, atol=0)
    torch.testing.assert_close(edit, torch.zeros_like(edit), rtol=0, atol=0)
    model.clean_limit.fill_(-100.)
    restored, local, unedited, edit = model(native, return_parts=True)
    assert restored.isfinite().all() and (edit <= noise.MAX_EDIT + 1e-7).all()
    torch.testing.assert_close(model(native), restored)


def test_paired_fit_path_differentiates_the_new_gain_only(monkeypatch):
    torch.manual_seed(23)
    model = example_model('posterior')
    model.clean_limit.fill_(-100.)
    clean = torch.randn(3, 256, dtype=torch.complex64)
    left = clean + .4 * torch.randn_like(clean)
    right = clean + .55 * torch.randn_like(clean)
    monkeypatch.setattr(run.base, 'DEVICE', torch.device('cpu'))
    statistics = run.prepare(model, (clean, left, right), 2, 'wisig')
    features, corr, power = statistics
    assert features.shape[:3] == (3, 3, noise.CHANNELS)
    assert torch.all(corr[2] == 0) and torch.any(corr[:2] != 0)
    assert power.shape == corr.shape and power.min() >= 0
    loss = noise.observation_loss(model.gain, *statistics)
    loss.backward()
    gradients = tuple(parameter.grad for parameter in model.gain.parameters())
    assert all(g.isfinite().all() for g in gradients) and any(torch.any(g != 0) for g in gradients)
