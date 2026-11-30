import pytest
import torch

from experiments.pamf_action_restore.operators import Action, real_dot
from experiments.pamf_lora_main.shared_observation_action_gain import (
    ActionGain, CORRECTION_CAP, SpectralAction, encode, reconstruct,
)
from experiments.pamf_lora_main.dura_real_gain_screen import packet_scale


@pytest.mark.parametrize('length', [256, 8192])
def test_observation_gain_adjoint_and_identity_are_consistent(length):
    torch.manual_seed(83)
    y = torch.randn(2, length, dtype=torch.complex64)
    x = torch.randn_like(y)
    h = torch.randn(2, 5, dtype=torch.complex64) / 2
    original = Action(h, 1+.12*y, .18*x)
    width = min(1024, length)
    gain = torch.linspace(.6, 1.8, width).expand(len(y), -1)
    adjusted = SpectralAction(original, gain)
    torch.testing.assert_close(real_dot(adjusted(x), y), real_dot(x, adjusted.adjoint(y)), atol=3e-4, rtol=1e-5)
    identity = SpectralAction(original, torch.ones_like(gain))
    assert torch.equal(identity(x), original(x))
    assert torch.equal(identity.adjoint(y), original.adjoint(y))


def test_reconstruction_learns_through_action_with_exact_initial_anchor_and_bounded_edit():
    torch.manual_seed(14)
    y = torch.randn(2, 256, dtype=torch.complex64)
    anchor = torch.randn_like(y)
    action = Action(torch.ones(2, 1, dtype=y.dtype), torch.ones_like(y), torch.zeros_like(y))
    other = y+.2*anchor
    inputs = encode(y, lambda data: (anchor, data, other, action, torch.ones(2)*.01, None))
    model = ActionGain()
    initial, _ = reconstruct(model, *inputs)
    assert torch.equal(initial, anchor)
    (initial-y).abs().square().mean().backward()
    gradient = model.net[-1].weight.grad
    assert torch.isfinite(gradient).all() and gradient.abs().sum() > 0
    with torch.no_grad():
        model.net[-1].bias.fill_(4.)
        edited, _ = reconstruct(model, *inputs)
    assert (packet_scale(edited-anchor) <= CORRECTION_CAP*packet_scale(anchor)+1e-6).all()
    assert not torch.equal(edited, anchor)
