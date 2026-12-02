import math
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from experiments.pamf_lora_main import dura_real_gain_lifted_detail as detail
from experiments.pamf_lora_main import dura_real_gain_lifted_detail_run as run
from experiments.pamf_restoration.models import pair


class Operator:
    def __call__(self, wave):
        return wave

    adjoint = __call__


class Estimator(nn.Module):
    def forward(self, wave, coarse, **kwargs):
        return Operator(), torch.full_like(wave[:, 0, 0], .25)


class Local(nn.Module):
    def forward(self, wave):
        return .8 * wave, None


class Prior(nn.Module):
    def forward(self, features):
        return features[:, :2] * .1


def example_model(anchor):
    original = nn.Module()
    original.packet = Local()
    original.physical = SimpleNamespace(coarse=nn.Identity(), estimator=Estimator(), scale_exponent=1.,
                                       variance_from_minimum=1e-5, priors=nn.ModuleList(Prior() for _ in range(3)))
    return detail.LiftedRecovery(original, anchor).eval()


def test_orthonormal_split_and_join():
    torch.manual_seed(7)
    wave = torch.randn(3, 8192, dtype=torch.complex64)
    low, high = detail.split(wave)
    torch.testing.assert_close(detail.join(low, high), wave, atol=3e-7, rtol=1e-5)
    torch.testing.assert_close(low.abs().square().sum() + high.abs().square().sum(), wave.abs().square().sum())


def test_curvature_ignores_affine_carrier_phase():
    torch.manual_seed(4)
    signal = torch.randn(2, 256, dtype=torch.complex128)
    time = torch.arange(256, dtype=torch.float64)
    rotated = signal * torch.exp(1j * (math.pi / 3 + .3 * time))
    for lag in detail.LAGS:
        torch.testing.assert_close(detail.closure(signal, lag), detail.closure(rotated, lag), atol=1e-12, rtol=0)


@pytest.mark.parametrize('width, anchor', [(8192, 'real_gain'), (256, 'posterior')])
def test_zero_start_and_average_preservation(width, anchor):
    torch.manual_seed(19)
    raw = torch.randn(2, width, dtype=torch.complex64)
    native = raw if anchor == 'real_gain' else pair(raw)
    model = example_model(anchor)
    output, _, reference, dose = model(native, return_parts=True)
    assert output.shape == native.shape and output.dtype == native.dtype
    torch.testing.assert_close(output, reference, atol=0, rtol=0)
    assert torch.count_nonzero(dose) == 0
    with torch.no_grad():
        model.detail.heads[-1].bias.fill_(.2)
    output, _, reference, dose = model(native, return_parts=True)
    assert torch.all(dose > 0) and torch.all(dose <= detail.MAX_EDIT + 1e-6)
    block = (output - reference).reshape(*native.shape[:-1], width // 8, 8).sum(-1)
    torch.testing.assert_close(block, torch.zeros_like(block), atol=1e-6, rtol=0)


def test_three_native_rows_fit_with_only_source_cues(monkeypatch):
    torch.manual_seed(81)
    model = example_model('posterior')
    clean = torch.randn(3, 256, dtype=torch.complex64)
    left, right = clean + .1 * torch.randn_like(clean), clean + .15 * torch.randn_like(clean)
    monkeypatch.setattr(run.base, 'DEVICE', torch.device('cpu'))
    bank, clean = run.prepare(model, (clean, left, right), 2, 'wisig')
    rows = torch.tensor([2, 0])
    output, anchor = run.restore_batch(model, bank, rows)
    loss = detail.source_loss(output, clean.index_select(0, rows), anchor)
    loss.backward()
    gradients = [parameter.grad for parameter in model.detail.parameters()]
    assert all(grad.isfinite().all() for grad in gradients) and any(torch.any(grad != 0) for grad in gradients)
