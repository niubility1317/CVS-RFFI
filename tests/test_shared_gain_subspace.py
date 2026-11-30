import numpy as np
import pytest
import torch

from experiments.pamf_lora_main import shared_gain_subspace as method
from experiments.pamf_lora_main import shared_learned_physical_gain as learned
from experiments.pamf_lora_main.dura_real_gain_screen import packet_scale


class IdentityAction:
    def __call__(self, signal):
        return signal

    def adjoint(self, signal):
        return signal


@pytest.mark.parametrize('length', [256, 8192])
def test_real_gain_improves_observation_fit_within_anchor_bound(length):
    torch.manual_seed(5)
    anchor = torch.randn(2, length, dtype=torch.complex64)
    innovation = torch.randn_like(anchor)
    innovation -= innovation.mean(dim=-1, keepdim=True)
    observed = anchor + .4*innovation
    variance = torch.full((len(anchor),), .01)
    edit = method.gain_delta(observed, anchor, anchor+innovation, IdentityAction(), variance)
    assert (packet_scale(observed-anchor-edit) < packet_scale(observed-anchor)).all()
    assert (packet_scale(edit) / packet_scale(anchor) <= method.MAX_RELATIVE_CHANGE + 1e-6).all()
    torch.testing.assert_close(edit.unflatten(-1, (-1, min(length, 1024))).mean(-1),
                               torch.zeros_like(edit.unflatten(-1, (-1, min(length, 1024))).mean(-1)), atol=1e-6, rtol=0)


def test_exact_anchor_has_no_change_and_blind_selection_excludes_old_ids():
    anchor = torch.randn(2, 256, dtype=torch.complex64)
    delta = method.gain_delta(anchor, anchor, anchor, IdentityAction(), torch.ones(2))
    assert torch.equal(delta, torch.zeros_like(delta))
    ids = np.arange(9000).astype(str)
    exposed = {'1050', '6000'}
    selected = method.select_wisig(ids, exposed)
    assert len(set(selected)) == method.WISIG_BLIND and selected.min() >= 1024
    assert not (set(ids[selected]) & exposed)


@pytest.mark.parametrize('length', [256, 8192])
def test_learned_real_gains_start_at_anchor_and_respect_edit_bound(length):
    signal = torch.randn(2, length, dtype=torch.complex64)
    anchor = signal.roll(1, dims=-1)
    encode = learned.encode(signal, lambda y: (anchor, y, y+anchor, IdentityAction(), torch.ones(2), None))
    model = learned.BandGain()
    original = model(*encode)
    assert torch.equal(original, anchor)
    original.abs().square().mean().backward()
    assert model.gain[-1].weight.grad.abs().max() > 0
    with torch.no_grad():
        model.gain[-1].bias.fill_(8.)
        edited = model(*encode)
        edit = edited-anchor
        assert (packet_scale(edit) <= method.MAX_RELATIVE_CHANGE*packet_scale(anchor)+1e-6).all()
        assert edit.unflatten(-1, (-1, min(length, 1024))).mean(-1).abs().max() < 1e-6


@pytest.mark.parametrize('length', [256, 8192])
def test_phase_preserving_gain_remains_positive_radial_for_strong_updates(length):
    torch.manual_seed(7)
    signal = torch.randn(2, length, dtype=torch.complex64)
    anchor = signal.roll(1, dims=-1)
    inputs = learned.encode(signal, lambda y: (anchor, y, 3j*y, IdentityAction(), torch.ones(2), None))
    model = learned.PhasePreservingBandGain()
    assert torch.equal(model(*inputs), anchor)
    with torch.no_grad():
        model.gain[-1].bias.copy_(torch.tensor([8., -8.]))
        restored = model(*inputs)
    width = min(length, 1024)
    a, b = (torch.fft.fft(w.unflatten(-1, (-1, width)), norm='ortho') for w in (anchor, restored))
    support = a.abs() > .02
    ratio = (b[support] * a[support].conj()) / a[support].abs().square()
    assert ratio.imag.abs().max() < 2e-5
    assert .49999 <= ratio.real.min() and ratio.real.max() <= 1.50001
    torch.testing.assert_close(a[..., 0], b[..., 0], atol=2e-6, rtol=0)
    assert not torch.equal(restored, anchor)
