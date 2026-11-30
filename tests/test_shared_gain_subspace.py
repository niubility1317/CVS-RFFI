import numpy as np
import pytest
import torch

from experiments.pamf_lora_main import shared_gain_subspace as method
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
