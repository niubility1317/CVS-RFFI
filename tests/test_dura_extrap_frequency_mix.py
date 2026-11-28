import torch

from experiments.pamf_lora_main.dura_real_gain_extrap_frequency_mix import ExtrapFrequencyMix


def test_initial_mix_is_mean_and_allows_finite_gradient():
    torch.manual_seed(17)
    y=torch.randn(2,256,dtype=torch.complex64);a=torch.randn(2,256,dtype=torch.complex64);b=torch.randn(2,256,dtype=torch.complex64)
    net=ExtrapFrequencyMix();out,weight=net(y,a,b)
    assert torch.allclose(out,(a+b)/2,atol=1e-6)
    assert torch.all(weight==.5)
    out.abs().square().mean().backward()
    assert torch.isfinite(net.net[-1].weight.grad).all() and net.net[-1].weight.grad.abs().sum()>0


def test_real_weight_can_extrapolate_and_stays_bounded():
    x=torch.randn(1,256,dtype=torch.complex64);net=ExtrapFrequencyMix()
    with torch.no_grad():net.net[-1].bias.fill_(2.)
    _,weight=net(x,x,x*2)
    assert torch.all((weight>1)&(weight<2))
