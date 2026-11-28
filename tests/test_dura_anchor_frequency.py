import torch

from experiments.pamf_lora_main.dura_real_gain_anchor_frequency import AnchorFrequencyGain


def test_zero_initialization_reproduces_dura_and_receives_gradient():
    torch.manual_seed(31)
    y=torch.randn(2,256,dtype=torch.complex64);a=torch.randn(2,256,dtype=torch.complex64);b=torch.randn(2,256,dtype=torch.complex64)
    net=AnchorFrequencyGain();out,weight=net(y,a,b)
    assert torch.allclose(out,a,atol=1e-6)
    assert torch.all(weight==1.)
    out.abs().square().mean().backward()
    assert torch.isfinite(net.net[-1].weight.grad).all() and net.net[-1].weight.grad.abs().sum()>0


def test_real_weight_is_bounded_near_anchor():
    x=torch.randn(1,256,dtype=torch.complex64);net=AnchorFrequencyGain()
    with torch.no_grad():net.net[-1].bias.fill_(3.)
    _,weight=net(x,x,x*2)
    assert torch.all((weight>=.75)&(weight<=1.25))
