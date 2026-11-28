import torch
from experiments.pamf_lora_main.dura_real_gain_sample_risk import source_sample_regret


def test_sample_regret_penalizes_worst_positive_errors_only():
    clean=torch.zeros(4, 3, dtype=torch.complex64)
    baseline=torch.ones_like(clean)
    candidate=torch.tensor([[0.5]*3,[1.0]*3,[2.0]*3,[3.0]*3],dtype=torch.complex64,requires_grad=True)
    loss=source_sample_regret(candidate,baseline,clean)
    assert torch.allclose(loss,torch.tensor(10.75))
    loss.backward()
    assert candidate.grad[:2].abs().sum() == 0
    assert candidate.grad[3].abs().sum() > candidate.grad[2].abs().sum()
