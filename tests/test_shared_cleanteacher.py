import torch

from experiments.pamf_lora_main import shared_cleanteacher_target as pilot
from experiments.pamf_lora_main import shared_fullfusion_target as full
from experiments.pamf_lora_main.shared_practical_urban_run import teacher_kl


def test_clean_teacher_is_frozen_but_preserved_signal_gets_gradient():
    teacher = torch.nn.Linear(4, 3).eval().requires_grad_(False)
    clean = torch.tensor([[1., 0., -1., 2.]])
    preserved = torch.tensor([[.2, .3, -.5, 1.]], requires_grad=True)
    loss = teacher_kl(teacher(clean), teacher(preserved))
    loss.backward()
    assert torch.isfinite(preserved.grad).all() and preserved.grad.norm() > 0
    assert all(p.grad is None for p in teacher.parameters())


def test_target_binds_clean_teacher_candidate():
    old = full.PARENT, full.candidate
    with pilot.target_scope():
        assert full.PARENT == pilot.PARENT
        assert full.candidate is pilot.candidate
        assert full.candidate.TRAIN_ACTION and full.candidate.ALL_PRIORS
    assert (full.PARENT, full.candidate) == old
