import torch
from experiments.pamf_lora_main.dura_real_gain_global_extrap import GlobalExtrapMix


def test_extrapolation_probability_and_initial_midpoint():
    torch.manual_seed(17)
    model = GlobalExtrapMix()
    y = torch.randn(2, 64, dtype=torch.complex64)
    a = torch.randn_like(y)
    b = torch.randn_like(y)
    out, probability = model(y, a, b)
    assert torch.allclose(out, (a+b)/2, atol=1e-6)
    assert torch.all((probability >= 0) & (probability <= 1))
    assert torch.all((3*probability-1 >= -1) & (3*probability-1 <= 2))
    out.abs().square().mean().backward()
    assert model.net[-1].weight.grad.norm() > 0
