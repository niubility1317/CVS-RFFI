"""Protect fresh fusion training from silent checkpoint or gradient reuse."""
from unittest import mock

import pytest
import torch
from torch import nn

from experiments.pamf_lora_main.dura_real_gain_scratch import LoRaScratchFusion, WiSigScratchFusion
from experiments.pamf_lora_main.dura_real_gain_scratch_train import verify_first_step


class Anchor(nn.Module):
    def __init__(self):
        super().__init__()
        self.gain = nn.Parameter(torch.tensor(0.9))

    def forward(self, value):
        return value * self.gain


def has_gradient(module):
    return any(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
               for p in module.parameters())


def test_source_smoke_rejects_disconnected_restoration_module():
    part = nn.Linear(2, 1)
    with pytest.raises(ValueError, match='action'):
        verify_first_step({'action': part})
    part(torch.ones(1, 2)).sum().backward()
    verify_first_step({'action': part})


def test_scratch_construction_reads_no_checkpoint():
    with mock.patch('torch.load', side_effect=AssertionError('unexpected checkpoint load')):
        torch.manual_seed(81)
        first = WiSigScratchFusion()
        torch.manual_seed(82)
        second = WiSigScratchFusion()
        lora = LoRaScratchFusion(Anchor())
    assert not torch.equal(next(first.dura.parameters()), next(second.dura.parameters()))
    assert all(p.requires_grad for p in first.parameters())
    assert all(p.requires_grad for p in lora.parameters())


@pytest.mark.skipif(not torch.cuda.is_available(), reason='full physical solver needs CUDA')
def test_wisig_all_restoration_components_receive_gradients():
    model = WiSigScratchFusion().cuda()
    x = torch.randn(2, 256, device='cuda', dtype=torch.complex64)
    output = model(x)
    assert output.shape == x.shape and torch.isfinite(output).all()
    (output - x).abs().square().mean().backward()
    for part in (model.dura.frozen.coarse, model.dura.frozen.estimator, model.dura.prior,
                 model.r17.frozen.coarse, model.r17.frozen.estimator, model.r17.prior,
                 model.gain):
        assert has_gradient(part)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='native physical solver needs CUDA')
def test_lora_full_packet_all_components_receive_gradients():
    model = LoRaScratchFusion(Anchor()).cuda()
    x = torch.randn(1, 8192, device='cuda', dtype=torch.complex64)
    output = model(x)
    assert output.shape == x.shape and torch.isfinite(output).all()
    (output - x).abs().square().mean().backward()
    for part in (model.anchor, model.r17.coarse, model.r17.estimator, model.r17.priors, model.gain):
        assert has_gradient(part)


@pytest.mark.parametrize('shape', [(2, 128), (2, 2, 256)])
def test_wisig_rejects_wrong_contract(shape):
    with pytest.raises(ValueError):
        WiSigScratchFusion()(torch.randn(*shape, dtype=torch.complex64))
