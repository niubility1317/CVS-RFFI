import torch

from experiments.pamf_lora_main.dura_real_gain_phase_frequency_mix import PhaseFrequencyMix


def test_initial_mix_and_phase_features_are_finite_with_gradients():
    torch.manual_seed(19)
    y=torch.randn(2,256,dtype=torch.complex64)
    a=torch.randn(2,256,dtype=torch.complex64)
    b=torch.randn(2,256,dtype=torch.complex64)
    net=PhaseFrequencyMix();out,weight=net(y,a,b)
    assert torch.allclose(out,(a+b)/2,atol=1e-6)
    assert torch.all(weight==.5)
    out.abs().square().mean().backward()
    assert torch.isfinite(net.net[-1].weight.grad).all()
    assert net.net[-1].weight.grad.abs().sum()>0


def test_zero_spectra_are_finite():
    x=torch.zeros(2,256,dtype=torch.complex64)
    out,weight=PhaseFrequencyMix()(x,x,x)
    assert torch.isfinite(out).all()
    assert torch.isfinite(weight).all()
