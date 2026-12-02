from types import SimpleNamespace

import pytest
import torch
from torch import nn

from experiments.pamf_lora_main.dura_real_gain_stage_conditioning import ANCHOR_EDIT_LIMIT, StageConditionedRecovery
from experiments.pamf_lora_main.dura_real_gain_stage_trust import FEATURES, TrustedStageRecovery
from experiments.pamf_lora_main.dura_real_gain_terminal_blend import TerminalPriorBlend
from experiments.pamf_lora_main.dura_real_gain_unified_paired_prior import endpoints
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
    with torch.no_grad():
        restored, readout = model.recover(raw, readout=True)
        assert len(readout.signals) == 3 and readout.variance.shape == (len(raw),)
        torch.testing.assert_close(readout.signals[-1], restored[0], rtol=0., atol=0.)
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


@pytest.mark.parametrize(('anchor', 'width'), [('real_gain', 8192), ('posterior', 256)])
def test_terminal_blend_preserves_exact_zero_edit_and_only_its_gate_learns(anchor, width):
    torch.manual_seed(15)
    short = TrustedStageRecovery(FrozenParent(), anchor)
    with torch.no_grad():
        short.conditioner[-1].bias[3] = 3.
    prior_state = short.original.physical.priors[-1].state_dict()
    matching = {f'original.physical.priors.2.{key}': value for key, value in prior_state.items()}
    different = {key: value + .2 for key, value in matching.items()}
    raw = torch.randn(2, width, dtype=torch.complex64)
    native = raw if width == 8192 else pair(raw)
    with torch.no_grad():
        torch.testing.assert_close(TerminalPriorBlend(short, matching)(native), short(native), atol=0, rtol=0)
    model = TerminalPriorBlend(short, different)
    output = model(native)
    assert output.shape == native.shape and output.dtype == native.dtype
    assert output.isfinite().all() and not torch.equal(output, short(native))
    output.abs().square().mean().backward()
    assert model.blend[-1].bias.grad.abs().item() > 0
    assert all(p.grad is None and not p.requires_grad for name, p in model.named_parameters() if not name.startswith('blend.'))


def test_trust_calibration_reserves_rows_within_each_source_group(monkeypatch):
    torch.manual_seed(8)
    model = TrustedStageRecovery(FrozenParent(), 'posterior')
    monkeypatch.setattr(model, 'source_features', lambda values: values)
    clean = torch.randn(3 * 7, FEATURES)
    left, right = clean + 5, clean + 4
    stats = model.calibrate(clean, left, right, per_group=7, smoke=False)
    assert stats['source_guard_fit_rows'] == 15
    assert stats['source_guard_calibration_rows'] == 6
    assert stats['source_clean_strength_p95'] < .05
    assert stats['source_practical_strength_median'] > .8
    assert model.trust(clean).isfinite().all()


def test_single_endpoint_preserves_three_observation_axes():
    view = torch.randn(3, 256, dtype=torch.complex64)

    def teacher(waves):
        assert waves.shape == (9, 256)
        return waves[:, :6].real

    waves, scores = endpoints(None, teacher, view, 2 * view, 3 * view,
                              branch_pair=lambda _, received: (received,))
    assert waves.shape == (3, 1, 3, 256)
    assert scores.shape == (3, 1, 3, 6)
    torch.testing.assert_close(scores[2, 0], 3 * view[:, :6].real)
