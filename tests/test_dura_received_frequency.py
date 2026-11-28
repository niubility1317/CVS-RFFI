import torch

from experiments.pamf_lora_main.dura_real_gain_received_frequency import ReceivedFrequencyGain


def test_zero_gain_keeps_dura_and_gradient_is_finite():
    torch.manual_seed(38)
    y=torch.randn(2,256,dtype=torch.complex64);a=torch.randn(2,256,dtype=torch.complex64);b=torch.randn(2,256,dtype=torch.complex64)
    net=ReceivedFrequencyGain();out,gain=net(y,a,b)
    assert torch.allclose(out,a,atol=1e-6) and torch.all(gain==0)
    out.abs().square().mean().backward()
    assert torch.isfinite(net.net[-1].weight.grad).all() and net.net[-1].weight.grad.abs().sum()>0


def test_real_residual_gain_is_bounded():
    x=torch.randn(1,256,dtype=torch.complex64);net=ReceivedFrequencyGain()
    with torch.no_grad():net.net[-1].bias.fill_(3.)
    _,gain=net(x,x,x*2)
    assert torch.all((gain>=-.5)&(gain<=.5))
