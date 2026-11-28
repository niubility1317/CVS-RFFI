import torch

from experiments.pamf_lora_main.dura_real_gain_hard_margin import hard_margin_loss


def test_hard_baseline_increases_margin_loss_and_target_gradient():
    logits = torch.zeros(2, 3, requires_grad=True)
    baseline = torch.tensor([[4., 0., 0.], [0., 4., 0.]])
    targets = torch.tensor([0, 0])
    both = torch.tensor([True, True])
    hard = torch.tensor([False, True])
    assert hard_margin_loss(logits, baseline, targets, hard) > hard_margin_loss(logits, baseline, targets, ~hard)
    hard_margin_loss(logits, baseline, targets, both).backward()
    assert logits.grad[1, 0] < logits.grad[0, 0] < 0


def test_inactive_pseudolabels_do_not_affect_loss():
    logits = torch.randn(2, 3, requires_grad=True)
    baseline = torch.randn(2, 3)
    loss = hard_margin_loss(logits, baseline, torch.tensor([0, 1]), torch.tensor([False, False]))
    assert loss.item() == 0
    loss.backward()
    assert torch.count_nonzero(logits.grad) == 0
