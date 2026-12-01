from types import SimpleNamespace

import numpy as np
import pytest
import torch

from experiments.pamf_action_restore.operators import Action
from experiments.pamf_lora_main import unified_guarded_map as method


def test_fractional_channel_residual_uses_the_same_real_linear_action():
    anchor = torch.tensor([[.8+.1j, 1-.3j, .4+.6j]], dtype=torch.complex64)
    full = anchor+torch.tensor([[.1j, -.2, .1-.1j]])
    phase = torch.tensor([[.6+.8j]])
    scale = torch.tensor([[.65]])
    action = Action(torch.tensor([[1., .2+.12j]]), torch.ones_like(anchor),
                    torch.full_like(anchor, .1j))
    observed = action(phase.conj()*full/scale)+.04
    encoded = (anchor, observed, scale, None, None, phase, None,
               torch.zeros(1, 4, 16), None, action)
    evidence = method.packet_evidence(encoded, full)
    reference = method.power(observed-action(phase.conj()*anchor/scale))
    for column, dose in zip((11, 12), method.DOSES, strict=True):
        interpolated = method.interpolate(anchor, full, torch.tensor([dose]))
        remaining = method.power(observed-action(phase.conj()*interpolated/scale))
        torch.testing.assert_close(evidence[:, column], (reference-remaining)/reference)


def test_guard_calibration_keeps_anchor_when_clean_is_harmed_or_evidence_is_weak():
    quiet = torch.tensor([True, False, False, False, False])
    gain = torch.tensor([[.1, -.1], [.18, -.1], [.18, -.1], [.18, -.1], [.18, -.1]])
    delta = torch.tensor([[-1, 0], [1, 0], [1, 0], [1, 0], [1, 0]])
    cutoff, _ = method.calibrate(gain, delta, quiet)
    assert cutoff==.12
    assert method.choose(gain, cutoff).tolist()==[0, 1, 1, 1, 1]
    cutoff, _ = method.calibrate(gain, torch.zeros_like(delta), quiet)
    assert cutoff==1.
    assert not method.choose(gain, cutoff).any()


@pytest.mark.parametrize(('length', 'dataset'), [(8192, 'lora'), (256, 'wisig')])
def test_real_dual_branch_shape_and_exact_guard_bypass(length, dataset):
    raw = torch.randn(1, length, dtype=torch.complex64, generator=torch.Generator().manual_seed(67))
    parent = method.wave.UnifiedInheritedFusion()
    corrective = method.wave.UnifiedCorrectiveMAP(parent, 1 if dataset=='lora' else 2)
    model = method.UnifiedGuardedMAP(corrective, method.DoseGuard())
    native = method.pair(raw) if dataset=='wisig' else raw
    with torch.inference_mode():
        _, anchor, unrestricted, guarded = model(native, include_diagnostic=True)
        for value in (anchor, unrestricted, guarded):
            assert value.shape==native.shape and value.dtype==native.dtype
            assert torch.isfinite(value).all()
        assert torch.equal(guarded, anchor)
        assert torch.equal(model(native), anchor)


def test_unchanged_source_dose_outcomes_train_only_the_move_factor():
    logits = torch.zeros((5, 2, 2), requires_grad=True)
    method.guard_loss(logits, torch.zeros((5, 2), dtype=torch.long)).backward()
    assert (logits.grad[..., 0]>0).all()
    assert not logits.grad[..., 1].any()


def test_source_replay_boolean_mask_does_not_require_torch_numpy_interop(monkeypatch):
    monkeypatch.setattr(method, 'DEVICE', 'cpu')
    monkeypatch.setattr(method, 'as_complex', lambda values: values)
    original_as_tensor = torch.as_tensor

    def without_numpy(values, **kwargs):
        if isinstance(values, np.ndarray):
            raise RuntimeError('NumPy bridge unavailable')
        return original_as_tensor(values, **kwargs)

    monkeypatch.setattr(torch, 'as_tensor', without_numpy)
    raw = torch.ones((2, 256), dtype=torch.complex64)
    scales = torch.ones((2, 1))
    encoded = (raw, raw, scales, raw, raw, scales, raw, torch.zeros(2, 4, 16), None, lambda iq: iq)
    corrective = SimpleNamespace(prepare=lambda iq: encoded, recover=lambda *encoded: raw)
    reader = lambda iq: torch.tensor([[10., 0.], [10., 0.]])
    _, delta, accepted, quiet = method.replay(
        corrective, reader, raw, raw, np.array([True, False]), 'wisig')
    assert quiet.dtype==torch.bool and quiet.tolist()==[True, False]
    assert accepted.all() and not delta.any()
