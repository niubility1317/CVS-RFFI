import torch

from experiments.pamf_lora_main.dura_real_gain_frequency_mix import FrequencyMix


def test_initial_mix_is_mean_and_allows_gradient():
    torch.manual_seed(4)
    y=torch.randn(3,256,dtype=torch.complex64)
    a=torch.randn(3,256,dtype=torch.complex64)
    b=torch.randn(3,256,dtype=torch.complex64)
    net=FrequencyMix()
    out,weight=net(y,a,b)
    assert torch.allclose(out,(a+b)/2,atol=1e-6)
    assert torch.all(weight == .5)
    out.abs().square().mean().backward()
    assert torch.isfinite(net.net[-1].weight.grad).all()
    assert net.net[-1].weight.grad.abs().sum() > 0


def test_per_frequency_weights_are_bounded():
    torch.manual_seed(5)
    x=torch.randn(2,256,dtype=torch.complex64)
    net=FrequencyMix()
    with torch.no_grad():net.net[-1].bias.fill_(3.)
    out,weight=net(x,x,x*2)
    assert out.shape == x.shape
    assert weight.shape == x.shape
    assert torch.all((weight > 0) & (weight < 1))
