import torch

from experiments.pamf_lora_main.shared_source_pseudolabel import source_pseudo_ce


def test_only_confident_clean_teacher_predictions_supervise_output():
    clean = torch.tensor([[8., 0., -2.], [0., 0., 0.], [0., 7., -1.]], requires_grad=True)
    restored = torch.tensor([[1., 0., 0.], [0., 0., 0.], [0., 1., 0.]], requires_grad=True)
    loss, accepted = source_pseudo_ce(clean, restored)
    expected = torch.nn.functional.cross_entropy(restored[[0, 2]], torch.tensor([0, 1]))
    torch.testing.assert_close(loss, expected)
    assert accepted.tolist() == [True, False, True]
    loss.backward()
    assert clean.grad is None and restored.grad is not None
    assert restored.grad[1].abs().sum() == 0


def test_empty_confident_set_has_finite_zero_loss_and_gradient():
    clean = torch.zeros(2, 3)
    restored = torch.randn(2, 3, requires_grad=True)
    loss, accepted = source_pseudo_ce(clean, restored)
    assert not accepted.any() and loss.item() == 0
    loss.backward()
    assert torch.isfinite(restored.grad).all() and restored.grad.abs().sum() == 0
