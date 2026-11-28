import torch

from experiments.pamf_lora_main.dura_real_gain_no_harm import no_harm_loss


def test_only_active_baseline_correct_examples_receive_harm_penalty():
    logits = torch.tensor([[0., 2.], [0., 2.], [0., 2.]], requires_grad=True)
    baseline = torch.tensor([[2., 0.], [0., 2.], [2., 0.]])
    targets = torch.tensor([0, 0, 0])
    active = torch.tensor([True, True, False])
    loss = no_harm_loss(logits, baseline, targets, active)
    loss.backward()
    assert loss.item() > 0
    assert logits.grad[0].abs().sum() > 0
    assert logits.grad[1:].abs().sum() == 0


def test_no_eligible_examples_are_finite_and_zero():
    logits = torch.tensor([[1., 2.]], requires_grad=True)
    loss = no_harm_loss(logits, torch.tensor([[1., 2.]]), torch.tensor([0]), torch.tensor([True]))
    loss.backward()
    assert loss.item() == 0
    assert torch.isfinite(logits.grad).all()
