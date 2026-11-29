import torch

from experiments.pamf_lora_main.shared_distilled_train import margin_retention


def test_margin_retention_uses_only_confident_clean_labels_with_agreeing_expert():
    clean = torch.tensor([[8., 0., 0.], [8., 0., 0.], [0., 0., 0.]])
    expert = torch.tensor([[4., 1., 0.], [0., 4., 0.], [4., 0., 0.]])
    student = torch.tensor([[1., 2., 0.], [0., 2., 0.], [0., 2., 0.]], requires_grad=True)
    loss, accepted = margin_retention(clean, expert, student)
    assert accepted == 1
    assert torch.allclose(loss, torch.tensor(4.))
    loss.backward()
    assert student.grad[0].abs().sum() > 0
    assert torch.equal(student.grad[1:], torch.zeros_like(student.grad[1:]))


def test_margin_retention_handles_no_accepted_labels_without_nan():
    clean = torch.zeros(2, 3)
    expert = torch.zeros(2, 3)
    student = torch.randn(2, 3, requires_grad=True)
    loss, accepted = margin_retention(clean, expert, student)
    assert accepted == 0
    assert torch.isfinite(loss) and loss == 0
    loss.backward()
    assert torch.equal(student.grad, torch.zeros_like(student.grad))
