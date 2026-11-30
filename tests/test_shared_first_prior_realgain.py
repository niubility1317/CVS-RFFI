import pytest
import torch
from torch import nn

from experiments.pamf_action_restore.operators import Action
from experiments.pamf_lora_main import shared_first_prior_realgain as fusion
from experiments.pamf_lora_main import shared_gain_subspace_score as scoring


@pytest.mark.parametrize('length', [8192, 256])
def test_native_zero_edit_and_nonzero_first_prior_gradient(length):
    generator = torch.Generator().manual_seed(132)
    observed = torch.randn((2, length), dtype=torch.complex64, generator=generator)
    coarse = .78*observed
    scale = torch.full((len(observed), 1), 2.)
    anchor = (.87+.04j)*observed*scale
    variance = torch.full((len(observed),), .3)
    kernel = torch.tensor([[1., .13-.06j]], dtype=observed.dtype).expand(len(observed),-1)
    action = Action(kernel,torch.ones_like(observed),torch.full_like(observed,.11j))
    original = nn.Conv1d(9,2,1).eval().requires_grad_(False)
    warm = fusion.r17.stage(original,observed,coarse,coarse,variance,action)

    def prepare(packet):
        return anchor, packet/scale, scale, coarse, warm, warm, anchor/scale, variance, action

    encoded = fusion.encode(observed*scale,prepare)
    model = fusion.FirstPriorRealGain(original)
    before = original.weight.detach().clone()
    first, final = model(*encoded)
    assert final.shape == observed.shape and final.dtype == observed.dtype
    assert torch.equal(first,anchor) and torch.equal(final,anchor)
    (final-observed*scale).abs().square().mean().backward()
    assert model.prior.weight.grad.abs().sum() > 0
    assert original.weight.grad is None
    assert torch.equal(before,original.weight)

    with torch.no_grad():
        model.prior.bias.add_(.1)
        model.spectral_gain[-1].bias.add_(.3)
        first, final = model(*encoded)
    assert not torch.equal(first,anchor)
    assert not torch.equal(final,first)
    rms = lambda x: x.abs().square().mean(-1).sqrt()
    assert (rms(final-anchor) <= fusion.CAP*rms(anchor)+1e-6).all()


def test_no_truth_side_use_of_a_prior_runs_frozen_handle(tmp_path):
    fusion.write(tmp_path/'state.json',dict(status=fusion.base.COMPLETE,run_id=fusion.previous.RUN,
        datasets=list(fusion.base.ROWS),views=list(fusion.base.VIEWS),target_truth_read=False))
    with pytest.raises(ValueError,match='Both blind matrices must freeze'):
        scoring.frozen_pair(tmp_path,fusion.PANEL)
