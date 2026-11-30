import pytest
import torch

from experiments.pamf_action_restore.operators import Action
from experiments.pamf_lora_main.dura_real_gain_screen import packet_scale
from experiments.pamf_lora_main.shared_posterior_risk import (
    CHOICES, FEATURES, PROBE_RADIUS, PosteriorRisk, choose, observations, pair_loss, posterior_probe,
)


@pytest.mark.parametrize('points', [256, 8192])
def test_posterior_probe_reduces_residual_and_uses_exact_bounded_wave(points):
    torch.manual_seed(7)
    received = torch.randn(2, points, dtype=torch.complex64)
    anchor = .8*received
    other = received.roll(1, -1)
    action = Action(received.new_ones((2, 1)), torch.ones_like(received), torch.full_like(received, .04j))
    noise = torch.full((2,), .06)

    probe, geom = posterior_probe(anchor, received, action, noise)
    assert (geom[:, 3] > 0).all()
    assert (packet_scale(probe-anchor) <= PROBE_RADIUS*packet_scale(anchor)+1e-6).all()

    def reader(s):
        return torch.stack([s[:, 0].real, s[:, 0].imag, s[:, 1].real], dim=-1)

    def prepare(y):
        return anchor, y, other, action, noise, None

    waves, predicted, features = observations(received, prepare, reader)
    assert features.shape == (2, CHOICES, FEATURES) and torch.isfinite(features).all()
    assert torch.equal(waves[:, 1], received)
    assert (predicted == torch.stack([reader(wave).argmax(-1) for wave in waves.unbind(1)], 1)).all()
    model = PosteriorRisk()
    loss = pair_loss(model(features).squeeze(-1), predicted==predicted[:, 1:2])
    loss.backward()
    assert torch.isfinite(model[-1].weight.grad).all() and model[-1].weight.grad.abs().sum() > 0


def test_switch_only_to_a_different_class_with_margin():
    risk = torch.tensor([[.3, 2.4, .49, -.9], [.3, 2.4, .0, .55], [.3, 10., 9., 8.]])
    classes = torch.tensor([[1, 1, 0, 4], [1, 1, 0, 4], [1, 1, 1, 1]])
    assert choose(risk, classes).tolist() == [0, 3, 0]
