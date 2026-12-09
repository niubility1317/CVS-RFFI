import torch

from experiments.pamf_lora_main.w24_r31_visible_supervision import coordinate_loss, select_fraction


def test_coordinate_teacher_rejects_unreliable_and_inactive_corrections():
    ce = torch.tensor([[1., .9, .8], [1., .8, .9], [1., 1.1, 1.2], [1., .9, .4]])
    error = torch.tensor([[2., 2.004, 2.03], [2., 1.98, 2.], [2., 1.9, 1.8], [2., 1.9, 1.8]])
    active = torch.tensor([True, True, True, False])
    torch.testing.assert_close(select_fraction(ce, error, active), torch.tensor([.5, .5, 0., 0.]))


def test_signed_coordinate_gradient_cannot_move_the_complement_or_bypass():
    rows = torch.tensor([[[1.+0j, 0j]], [[1.+0j, 0j]]])
    proposals = torch.zeros(2, 1, 2, dtype=torch.complex64, requires_grad=True)
    target = torch.tensor([[-1.], [1.]])
    loss = coordinate_loss(rows, target, torch.ones(2), proposals, torch.tensor([True, False]))
    gradient, = torch.autograd.grad(loss, proposals)
    torch.testing.assert_close(gradient, torch.tensor([[[2.+0j, 0j]], [[0j, 0j]]]))
