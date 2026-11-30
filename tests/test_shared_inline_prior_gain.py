import pytest
import torch
from torch import nn

from experiments.pamf_action_restore.operators import Action
from experiments.pamf_lora_main import shared_gain_subspace_score as scoring
from experiments.pamf_lora_main import shared_inline_prior_gain as method


@pytest.mark.parametrize('length', (8192, 256))
def test_native_anchor_identity_and_gradient_through_frozen_tail(length):
    rng = torch.Generator().manual_seed(23)
    received = torch.randn((2,length),dtype=torch.complex64,generator=rng)
    coarse = .77*received
    scale = torch.full((2,1),2.)
    anchors = (.83+.11j)*received*scale
    variances = torch.full((2,),.25)
    kernel = torch.tensor([[1.,.14-.04j]],dtype=received.dtype).expand(len(received),-1)
    action = Action(kernel,torch.ones_like(received),torch.full_like(received,.12j))
    cores = [nn.Conv1d(9,2,1).eval().requires_grad_(False) for _ in range(3)]
    warm = method.r17.stage(cores[0],received,coarse,coarse,variances,action)
    middle = method.r17.stage(cores[1],received,coarse,warm,variances,action)
    original = method.r17.stage(cores[2],received,coarse,middle,variances,action)

    def prepare(x):
        return anchors, x/scale, scale, coarse, warm, original, anchors/scale, variances, action

    values = method.encode(received*scale,prepare)
    model = method.InlinePriorGain(cores[0])
    ungeared,recovered = model(cores[1:],*values,include_diagnostic=True)
    assert recovered.shape == received.shape and recovered.dtype == received.dtype
    assert torch.equal(recovered,anchors) and torch.equal(ungeared,anchors)
    (recovered-received*scale).abs().square().mean().backward()
    assert model.prior.weight.grad.abs().sum() > 0
    assert model.gain[-1].weight.grad.abs().sum() > 0
    assert all(param.grad is None for core in cores for param in core.parameters())

    with torch.no_grad():
        model.gain[-1].bias.fill_(.2)
        ungained,recovered = model(cores[1:],*values,include_diagnostic=True)
    assert torch.equal(ungained,anchors)
    assert not torch.equal(recovered,ungained)


def test_truth_side_rejects_incomplete_declared_inline_run(tmp_path):
    method.write(tmp_path/'state.json',dict(run_id=method.RUN,status='RUNNING',
                                           datasets=list(method.base.ROWS),target_truth_read=False))
    with pytest.raises(ValueError,match='Both blind matrices must freeze'):
        scoring.frozen_pair(tmp_path,method.PANEL)
