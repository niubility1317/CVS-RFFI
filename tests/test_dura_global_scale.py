import torch
from experiments.pamf_lora_main.dura_real_gain_global_scale import GlobalDuraScale


def test_scale_initially_preserves_dura_and_has_bounded_trainable_gain():
    torch.manual_seed(9)
    model = GlobalDuraScale()
    y = torch.randn(2, 256, dtype=torch.complex64)
    a = torch.randn_like(y)
    b = torch.randn_like(y)
    out, gain = model(y, a, b)
    assert torch.allclose(out, a, atol=1e-6)
    assert torch.all((gain >= .5) & (gain <= 1.5))
    out.abs().square().mean().backward()
    assert torch.isfinite(model.net[-1].weight.grad).all()
    assert model.net[-1].weight.grad.norm() > 0
