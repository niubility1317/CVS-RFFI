import torch
from experiments.pamf_lora_main.dura_real_gain_class_gate import ClassAwareGate, class_gate_features


def test_class_gate_features_use_packet_predictions_and_are_scale_invariant():
    torch.manual_seed(21)
    a,b=torch.randn(3,10),torch.randn(3,10)
    x,y=torch.randn(3,64,dtype=torch.complex64),torch.randn(3,64,dtype=torch.complex64)
    features=class_gate_features(a,b,x,y)
    assert features.shape==(3,21) and torch.isfinite(features).all()
    assert torch.allclose(features,class_gate_features(a,b,2*x,2*y),atol=1e-6)
    model=ClassAwareGate();model(features).sum().backward()
    assert torch.isfinite(model.net[-1].weight.grad).all() and model.net[-1].weight.grad.norm()>0
