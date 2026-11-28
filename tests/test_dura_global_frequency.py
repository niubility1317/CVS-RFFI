import torch

from experiments.pamf_lora_main.dura_real_gain_global_frequency import GlobalFrequencyMix


def test_frequency_mix_is_bounded_phase_equivariant_and_trainable():
    torch.manual_seed(4)
    model = GlobalFrequencyMix()
    x = torch.randn(3, 256, dtype=torch.complex64)
    a = torch.randn_like(x)
    b = torch.randn_like(x)
    out, weight = model(x, a, b)
    assert out.shape == x.shape and weight.shape == x.shape
    assert torch.isfinite(out).all() and ((weight >= 0) & (weight <= 1)).all()
    assert torch.allclose(out, (a+b)/2, atol=1e-6)
    torch.nn.init.normal_(model.net[-1].weight, std=0.02)
    out, weight = model(x, a, b)
    phase = torch.exp(torch.tensor(0.7j))
    rotated, rw = model(x*phase, a*phase, b*phase)
    assert torch.allclose(rotated, out*phase, atol=1e-6)
    assert torch.allclose(rw, weight, atol=1e-6)
    out.abs().square().mean().backward()
    assert torch.isfinite(model.net[-1].weight.grad).all()
    assert model.net[-1].weight.grad.norm() > 0
