import pytest
import torch


def test_three_fresh_training_phases_cover_fixed_budget():
    from experiments.pamf_lora_main import dura_real_gain_multiview_source as candidate
    assert [candidate.phase_of(i) for i in (1, 6000, 6001, 12000, 12001, 18000)] == [
        'anchor', 'anchor', 'physical', 'physical', 'joint', 'joint']
    with pytest.raises(ValueError):
        candidate.phase_of(18001)


def test_joint_branch_retention_trains_both_branches_without_teacher_gradients():
    from experiments.pamf_lora_main import dura_real_gain_multiview_source as candidate
    clean = torch.ones(2, 8, dtype=torch.complex64)
    anchor = torch.full((2, 8), 0.5 + 0j, requires_grad=True)
    physical = torch.full((2, 8), 0.7 + 0j, requires_grad=True)
    teacher_anchor = torch.full((2, 8), 1.1 + 0j, requires_grad=True)
    teacher_physical = torch.full((2, 8), 1.2 + 0j, requires_grad=True)
    loss = candidate.branch_retention(anchor, physical, clean, teacher_anchor, teacher_physical)
    loss.backward()
    assert anchor.grad.abs().sum() > 0
    assert physical.grad.abs().sum() > 0
    assert teacher_anchor.grad is None and teacher_physical.grad is None


def test_wisig_source_views_cover_six_registered_practical_scenarios():
    from experiments.pamf_lora_main import dura_real_gain_multiview_source as candidate
    from experiments.pamf_lora_main.dura_real_gain_scratch_formal import VIEWS
    assert candidate.SOURCE_SCENES == VIEWS[1:]


def test_wisig_teacher_is_frozen_source_r17_waveform():
    from experiments.pamf_lora_main import dura_real_gain_multiview_source as candidate
    observed = torch.ones(2, 8, dtype=torch.complex64, requires_grad=True)
    def source_r17(x):
        return (x * 2, 'unused source context')
    result = candidate.wisig_teacher_target(source_r17, observed)
    assert torch.equal(result, torch.full_like(observed, 2))
    assert not result.requires_grad
