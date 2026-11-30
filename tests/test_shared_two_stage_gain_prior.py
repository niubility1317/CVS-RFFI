import pytest
import torch

from experiments.pamf_action_restore.operators import Action
from experiments.pamf_lora_main.dura_real_gain_screen import packet_scale
from experiments.pamf_lora_main.shared_two_stage_gain_prior import CORRECTION_CAP, TwoStageGainPrior, encode


@pytest.mark.parametrize('points', [256, 8192])
def test_two_map_stages_start_at_anchor_and_keep_a_waveform_cap(points):
    torch.manual_seed(14)
    observed = torch.randn(1, points, dtype=torch.complex64)
    anchor = observed + .15*torch.randn_like(observed)
    other = observed.roll(1, dims=-1)
    action = Action(torch.ones(1, 1, dtype=observed.dtype), torch.ones_like(observed), torch.zeros_like(observed))
    inputs = encode(observed, lambda y: (anchor, y, other, action, torch.tensor([.04]), None))
    model = TwoStageGainPrior()
    first, final = model(*inputs)
    assert torch.equal(first, anchor) and torch.equal(final, anchor)
    (final - observed).abs().square().mean().backward()
    for gradient in (model.iq.out.weight.grad, model.spectral[-1].weight.grad):
        assert torch.isfinite(gradient).all() and gradient.abs().sum() > 0
    with torch.no_grad():
        model.iq.out.bias.fill_(3.)
        model.spectral[-1].bias.fill_(2.)
        first, final = model(*inputs)
    assert not torch.equal(first, final)
    for stage in (first, final):
        assert (packet_scale(stage-anchor) <= CORRECTION_CAP*packet_scale(anchor)+2e-6).all()
