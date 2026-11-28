import torch
from experiments.pamf_lora_main.dura_real_gain_trio_gate import TrioGate, trio_features


def test_trio_features_are_packetwise_scale_invariant_and_trainable():
    torch.manual_seed(5)
    logits=[torch.randn(4,10) for _ in range(3)]
    waves=[torch.randn(4,64,dtype=torch.complex64) for _ in range(3)]
    x=trio_features(logits,waves)
    assert x.shape==(4,32) and torch.isfinite(x).all()
    assert torch.allclose(x,trio_features(logits,[2*w for w in waves]),atol=1e-6)
    net=TrioGate();net(x).square().mean().backward()
    assert torch.isfinite(net.net[-1].weight.grad).all() and net.net[-1].weight.grad.norm()>0
