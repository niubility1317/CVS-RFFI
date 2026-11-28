import torch

from experiments.pamf_lora_main.dura_real_gain_frequency_oracle import frequency_oracle_loss


def test_source_iq_oracle_prefers_better_branch_and_ignores_ties():
    clean = torch.zeros(2, 16, dtype=torch.complex64)
    dura = clean.clone()
    r17 = torch.ones_like(clean)
    logits = torch.zeros(2, 16, requires_grad=True)
    loss = frequency_oracle_loss(logits.sigmoid(), clean, dura, r17)
    loss.backward()
    assert logits.grad[:, 0].max() < 0
    assert torch.count_nonzero(logits.grad[:, 1:]) == 0
    assert frequency_oracle_loss(logits.sigmoid(), clean, dura, dura).item() == 0


def test_oracle_branch_swap_has_equal_loss_and_gradient():
    clean = torch.zeros(1, 8, dtype=torch.complex64)
    a = torch.ones_like(clean)
    b = torch.zeros_like(clean)
    w = torch.full((1, 8), 0.3, requires_grad=True)
    left = frequency_oracle_loss(w, clean, a, b)
    right = frequency_oracle_loss(1 - w, clean, b, a)
    assert torch.allclose(left, right)
    assert torch.allclose(torch.autograd.grad(left, w, retain_graph=True)[0],
                          torch.autograd.grad(right, w)[0])
