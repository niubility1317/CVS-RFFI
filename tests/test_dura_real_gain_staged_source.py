import pytest
import torch

from experiments.pamf_lora_main.dura_real_gain_staged_source import phase_of, teacher_loss


@pytest.mark.parametrize(('step', 'expected'), [(1, 'anchor'), (3000, 'anchor'), (3001, 'physical'),
                                                (6000, 'physical'), (6001, 'joint'), (9000, 'joint')])
def test_phase_boundaries_are_fixed_before_training(step, expected):
    assert phase_of(step) == expected


@pytest.mark.parametrize('step', [0, 9001])
def test_unregistered_step_is_rejected(step):
    with pytest.raises(ValueError):
        phase_of(step)


def test_source_teacher_loss_is_zero_only_for_matching_inputs():
    clean = torch.ones(2, 16, dtype=torch.complex64)
    candidate = clean.clone().requires_grad_()
    assert teacher_loss(candidate, clean, clean).item() == 0
    loss = teacher_loss(candidate * .8, clean, clean)
    loss.backward()
    assert loss.item() > 0 and candidate.grad.abs().sum() > 0
