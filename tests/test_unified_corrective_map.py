import pytest
import torch
from torch import nn

from experiments.pamf_action_restore.operators import Action
from experiments.pamf_lora_main import unified_corrective_map as method
from experiments.pamf_lora_main.unified_inherited_fusion import NativePosteriorPath, WaveformGate


class PacketBranch(nn.Module):
    def forward(self, raw):
        return raw*(.81+.12j), torch.full((len(raw), 8), .5, device=raw.device)


class ActionEstimator(nn.Module):
    def forward(self, received, coarse, *, variance_from_minimum):
        batch, _, length = received.shape
        kernel = torch.tensor([[1., .12-.05j]], dtype=torch.complex64).expand(batch, -1)
        main = torch.ones((batch, length), dtype=torch.complex64)
        return Action(kernel, main, main*.09j), torch.full((batch,), .2, dtype=received.dtype)


@pytest.mark.parametrize(('length', 'dataset'), [(8192, 'lora'), (256, 'wisig')])
def test_published_native_components_construct_and_execute_together(length, dataset):
    parent = method.UnifiedInheritedFusion()
    model = method.UnifiedCorrectiveMAP(parent, 1 if dataset=='lora' else 2)
    raw = torch.randn(1, length, dtype=torch.complex64, generator=torch.Generator().manual_seed(49))
    with torch.inference_mode():
        method.parity_smoke(model, raw, dataset)


@pytest.mark.parametrize(('length', 'anchor', 'dataset'), [(8192, 1, 'lora'), (256, 2, 'wisig')])
def test_matching_native_interfaces_freeze_official_branches_and_learn_inside_map(length, anchor, dataset):
    parent = method.UnifiedInheritedFusion.__new__(method.UnifiedInheritedFusion)
    nn.Module.__init__(parent)
    parent.packet = PacketBranch()
    parent.physical = NativePosteriorPath.__new__(NativePosteriorPath)
    nn.Module.__init__(parent.physical)
    parent.physical.coarse = nn.Identity()
    parent.physical.estimator = ActionEstimator()
    parent.physical.priors = nn.ModuleList(nn.Conv1d(9, 2, 1) for _ in range(3))
    parent.physical.register_buffer('scale_exponent', torch.ones(()))
    parent.physical.register_buffer('variance_from_minimum', torch.tensor(False))
    parent.gate = WaveformGate()
    model = method.UnifiedCorrectiveMAP(parent, anchor)
    raw = torch.randn(2, length, dtype=torch.complex64, generator=torch.Generator().manual_seed(55))
    native = method.pair(raw) if dataset=='wisig' else raw
    method.parity_smoke(model, raw, dataset)

    old, no_gain, result = model(native, include_diagnostic=True)
    assert old.shape==no_gain.shape==result.shape==native.shape
    assert result.dtype==native.dtype
    (result-native*.5).abs().square().mean().backward()
    assert model.prior.weight.grad.abs().sum()>0
    assert model.gain[-1].weight.grad.abs().sum()>0
    assert all(p.grad is None and not p.requires_grad for p in parent.parameters())

    with torch.no_grad():
        model.gain[-1].bias.fill_(.2)
        unchanged_old, unchanged_ungained, changed = model(native, include_diagnostic=True)
    torch.testing.assert_close(unchanged_old, old, atol=0, rtol=0)
    torch.testing.assert_close(unchanged_ungained, no_gain, atol=0, rtol=0)
    assert not torch.equal(changed, result)
