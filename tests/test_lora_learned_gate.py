import torch

from experiments.pamf_lora_main.dura_real_gain_learned_gate import LearnedPacketGate, gate_features


def test_gate_features_are_packet_local_and_class_permutation_invariant():
    torch.manual_seed(23)
    a=torch.randn(3,10);b=torch.randn(3,10)
    x=torch.randn(3,32,dtype=torch.complex64);y=torch.randn(3,32,dtype=torch.complex64)
    perm=torch.randperm(10)
    assert torch.allclose(gate_features(a,b,x,y),gate_features(a[:,perm],b[:,perm],x,y),atol=1e-6)
    assert torch.allclose(gate_features(a,b,x,y)[1],gate_features(a[1:2],b[1:2],x[1:2],y[1:2])[0])
    model=LearnedPacketGate();assert model(gate_features(a,b,x,y)).shape==(3,)


def test_gate_zero_input_is_finite():
    z=torch.zeros(2,10);x=torch.zeros(2,32,dtype=torch.complex64)
    assert torch.isfinite(gate_features(z,z,x,x)).all()
