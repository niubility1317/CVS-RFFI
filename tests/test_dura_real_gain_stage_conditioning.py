from types import SimpleNamespace

import pytest
import torch
from torch import nn

from experiments.pamf_lora_main.dura_real_gain_stage_conditioning import ANCHOR_EDIT_LIMIT, StageConditionedRecovery
from experiments.pamf_restoration.models import pair


class ScalarAction:
    def __call__(self, signal):
        return .75 * signal

    adjoint = __call__


class FrozenParent(nn.Module):
    def __init__(self):
        super().__init__()
        self.coarse = nn.Conv1d(2, 2, 1)
        self.priors = nn.ModuleList(nn.Conv1d(9, 2, 1) for _ in range(3))
        self.physical = SimpleNamespace(coarse=self.coarse, priors=self.priors, estimator=self.estimate,
                                        scale_exponent=0, variance_from_minimum=False)

    def estimate(self, received, coarse, *, variance_from_minimum):
        return ScalarAction(), received.new_full((len(received),), .1)

    def packet(self, received):
        return .95 * received, None


@pytest.mark.parametrize(('anchor', 'width'), [('real_gain', 8192), ('posterior', 256)])
def test_stage_conditioner_has_native_outputs_and_learning_signal(anchor, width):
    torch.manual_seed(5)
    model = StageConditionedRecovery(FrozenParent(), anchor)
    raw = torch.randn(2, width, dtype=torch.complex64)
    native = raw if width == 8192 else pair(raw)
    output = model(native)
    assert output.shape == native.shape and output.dtype == native.dtype
    if anchor == 'real_gain':
        torch.testing.assert_close(output, model.original.packet(raw)[0], atol=0, rtol=0)
    loss = output.real.square().mean()
    loss.backward()
    first_grad = model.conditioner[-1].weight.grad
    assert first_grad.isfinite().all() and first_grad.abs().sum() > 0
    assert all(parameter.grad is None for parameter in model.original.parameters())
    with torch.no_grad():
        model.conditioner[-1].bias.fill_(8.)
        changed = model(native)
    assert changed.isfinite().all() and not torch.equal(changed, output)
    if anchor == 'real_gain':
        assert ((changed - output).norm(dim=1) <= (ANCHOR_EDIT_LIMIT + 1e-6) * output.norm(dim=1)).all()


@pytest.mark.parametrize('received', [torch.zeros(1, 256, dtype=torch.complex64),
                                      torch.zeros(1, 2, 8192), torch.zeros(1, 2, 256, dtype=torch.float64)])
def test_stage_conditioner_rejects_wrong_native_grid(received):
    model = StageConditionedRecovery(FrozenParent(), 'posterior')
    with pytest.raises(ValueError, match='native'):
        model(received)
