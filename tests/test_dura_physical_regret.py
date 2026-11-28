import torch

from experiments.pamf_lora_main.dura_real_gain_physical_regret import physical_regret


def test_regret_penalizes_only_errors_above_best_frozen_teacher():
    clean = torch.zeros((2, 2), dtype=torch.complex64)
    candidate = torch.tensor([[2., 2.], [.5, .5]], requires_grad=True)
    teacher_a = torch.tensor([[1., 1.], [1., 1.]])
    teacher_b = torch.tensor([[1.5, 1.5], [2., 2.]])
    loss = physical_regret(candidate, clean, teacher_a, teacher_b)
    loss.backward()
    assert torch.isclose(loss, torch.tensor(1.5))
    assert candidate.grad[0].abs().sum() > 0
    assert candidate.grad[1].abs().sum() == 0
