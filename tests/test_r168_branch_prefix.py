import pytest
import torch

from experiments.pamf_lora_main.r168_branch_prefix import BranchModel, Protection, direct_action


@pytest.mark.parametrize("length", (256,8192))
def test_native_branch_limits_and_exact_identity_bypass(length):
    torch.manual_seed(4)
    x = torch.randn(2,length,dtype=torch.complex64)
    model = BranchModel(length == 256)
    p, logits, features = model.controls(x)
    answer = model.restore(x,p,"joint")
    torch.testing.assert_close(answer,x,atol=2e-6,rtol=2e-6)
    recovered, used = Protection.select(x,2*x,logits.max(-1).values,float("inf"))
    assert torch.equal(x,recovered) and not used.any()
    assert features.shape == (2,52)


@pytest.mark.parametrize("length",(256,8192))
def test_delay_gain_adjoint_reuses_edge_and_sampling_coordinates(length):
    torch.manual_seed(19)
    x = torch.randn(2,length,dtype=torch.complex64)
    y = torch.randn_like(x)
    offset = torch.tensor([-2.7,3.16],requires_grad=True)
    drift, phase, slope, gain = (torch.tensor([.2,-.1]) for _ in range(4))
    a=direct_action(offset,drift,phase,slope,gain,length,length == 256)
    left = (a.apply(x).conj()*y).real.sum()
    right = (x.conj()*a.adjoint(y)).real.sum()
    torch.testing.assert_close(left,right,atol=2e-4,rtol=3e-5)
    left.backward()
    assert offset.grad.isfinite().all() and offset.grad.abs().min()>0
