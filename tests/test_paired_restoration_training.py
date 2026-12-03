import pytest
import torch
from torch import nn

from experiments.pamf_lora_main.paired_restoration_training import (
    TrainingBudget, check_training_predecessors, dura_windows, train_branch,
)


def test_fusion_requires_both_newly_trained_dataset_matched_branches():
    with pytest.raises(ValueError, match='both'):
        check_training_predecessors('fusion', 'wisig', {'physical': {'dataset': 'wisig'}})
    with pytest.raises(ValueError, match='dataset'):
        check_training_predecessors('fusion', 'wisig', {
            'physical': {'dataset': 'wisig'}, 'gain': {'dataset': 'lora'}})
    check_training_predecessors('fusion', 'wisig', {
        'physical': {'dataset': 'wisig'}, 'gain': {'dataset': 'wisig'}})


def test_single_branches_have_no_new_training_predecessor():
    check_training_predecessors('physical', 'lora', {})
    check_training_predecessors('gain', 'wisig', {})


class FakeBranch(nn.Module):
    def __init__(self, name):
        super().__init__()
        setattr(self, name, nn.Linear(2, 2, bias=False))
        self.name = name

    def forward(self, x):
        y = getattr(self, self.name)(torch.view_as_real(x).float())
        return torch.view_as_complex(y.contiguous()), None


class FakeModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.physical = FakeBranch('priors')
        self.packet = FakeBranch('gain')


@pytest.mark.parametrize('method', ['physical', 'gain'])
def test_standalone_fit_updates_only_its_selected_branch(method):
    torch.manual_seed(37)
    model = FakeModel()
    original = {key: value.clone() for key, value in model.state_dict().items()}
    clean = torch.randn((5, 8), dtype=torch.complex64)
    waves = (clean, clean * .8, clean * 1.2)

    def teacher(x):
        return torch.stack((x.real.mean(-1), x.imag.mean(-1)), dim=-1)

    train_branch(model, method, waves, teacher(clean).detach(), teacher, torch.arange(5),
                 TrainingBudget(steps=2, batch=3, seed=4, learning_rate=.01))
    selected = 'physical' if method == 'physical' else 'packet'
    assert any(not torch.equal(value, original[key]) for key, value in model.state_dict().items()
               if key.startswith(selected))
    assert all(torch.equal(value, original[key]) for key, value in model.state_dict().items()
               if not key.startswith(selected))


def test_dura_window_interface_and_parameter_gradients():
    model = nn.Conv1d(2, 2, 1, bias=True)
    clean = torch.randn((2, 512), dtype=torch.complex64)
    result = dura_windows(model, clean)
    assert result.shape == clean.shape and result.isfinite().all()
    torch.testing.assert_close(dura_windows(model, clean * 3), result * 3, rtol=1.e-5, atol=1.e-6)
    result.abs().square().mean().backward()
    assert model.weight.grad is not None and model.weight.grad.norm() > 0
    with pytest.raises(ValueError, match='256'):
        dura_windows(model, clean[:, :-1])
