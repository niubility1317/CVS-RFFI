from types import SimpleNamespace

import pytest
import torch
from torch import nn

from experiments.pamf_lora_main.dura_real_gain_paired_spectrum import (
    EDIT_LIMIT,
    PairedSpectrumRecovery,
    from_spectral_blocks,
    paired_terms,
    solve_gains,
    spectral_blocks,
)
from experiments.pamf_restoration.models import complex_iq, pair


@pytest.mark.parametrize('length', [256, 8192])
def test_spectral_blocks_roundtrip_has_no_gaps_or_frequency_reordering(length):
    wave = torch.randn(2, 1, length, dtype=torch.complex64)
    grid = spectral_blocks(wave).squeeze(-1)
    torch.testing.assert_close(from_spectral_blocks(grid), wave[:, 0], atol=2e-6, rtol=2e-6)


def test_paired_ridge_uses_signed_real_and_quadrature_directions():
    torch.manual_seed(93)
    left, right = torch.randn(2, 4, 4, 16, 2, 3, 8, dtype=torch.complex64)
    expected = torch.randn(4, 16, 8).clamp(-2., 2.) * .15
    target_left = (left * expected[None,:,:,None,None]).sum(-1)
    target_right = (right * expected[None,:,:,None,None]).sum(-1)
    gram, rhs = paired_terms(left,right,torch.zeros_like(left),target_left,target_right)
    torch.testing.assert_close(rhs,(gram @ expected.unsqueeze(-1)).squeeze(-1),atol=1e-5,rtol=2e-6)
    gains = solve_gains(gram.double(),rhs.double()).float()
    assert (gains-expected).norm() < .08 * expected.norm()


class Packet(nn.Module):
    def forward(self, raw):
        return 1.1 * raw, None


class Operator:
    def __call__(self, wave):
        return .7 * wave
    adjoint = __call__


class Estimator(nn.Module):
    def forward(self, measured, coarse, *, variance_from_minimum):
        return Operator(), torch.full((len(measured),), .04, device=measured.device)


class Prior(nn.Module):
    def forward(self, x):
        return .2 * x[:,4:6]


@pytest.mark.parametrize('paired', [False, True])
def test_candidate_preserves_the_native_anchor_at_zero_dose(paired):
    physical = nn.Module()
    physical.coarse = nn.Identity()
    physical.estimator = Estimator()
    physical.priors = nn.ModuleList([Prior(),Prior(),Prior()])
    physical.scale_exponent, physical.variance_from_minimum = 1.,False
    original = SimpleNamespace(packet=Packet(),physical=physical,
                               eval=lambda: SimpleNamespace(requires_grad_=lambda _: None))
    model = PairedSpectrumRecovery(original,'posterior' if paired else 'real_gain').eval()
    raw = torch.randn(3,256 if paired else 8192,dtype=torch.complex64)
    received = pair(raw) if paired else raw
    zero, _, anchor, _ = model(received,return_parts=True)
    torch.testing.assert_close(zero,anchor,atol=0,rtol=0)
    assert zero.dtype == received.dtype and zero.shape == received.shape
    model.gains.fill_(.4)
    model.clean_limit.fill_(10.)
    torch.testing.assert_close(model(received),anchor,atol=0,rtol=0)
    model.clean_limit.fill_(-10.)
    result = model(received)
    q = complex_iq(result-anchor) if paired else result-anchor
    reference = complex_iq(anchor) if paired else anchor
    assert q.isfinite().all() and (q.norm(dim=-1) <= EDIT_LIMIT*reference.norm(dim=-1)+2e-5).all()
