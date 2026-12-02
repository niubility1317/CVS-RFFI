import pytest
import torch

from experiments.cric_dura_comparison.io import write
from experiments.pamf_lora_main import dura_real_gain_soft_identity_risk_run as run
from experiments.pamf_lora_main.dura_real_gain_soft_identity_risk import SoftIdentitySessionRisk
from experiments.pamf_lora_main.dura_real_gain_source_session_risk import SessionRisk


def test_unobserved_soft_identity_history_reproduces_original_session_risk():
    groups = torch.tensor([0, 0, 1, 1])
    probabilities = torch.tensor([[.85, .15], [.1, .9], [.7, .3], [.15, .85]])
    practical = torch.tensor([.8, -.2, .4, .1])
    keep = torch.tensor([0., .04, -.01, .1])
    original = SessionRisk(2, 'cpu')
    conditional = SoftIdentitySessionRisk(2, 2, 'cpu')
    torch.testing.assert_close(conditional.loss(practical, keep, groups, probabilities),
                               original.loss(practical + keep, groups))


def test_soft_identity_reweights_harmed_cells_locally_without_reweighting_clean():
    groups = torch.tensor([0, 0, 1, 1])
    probabilities = torch.tensor([[.93, .07], [.07, .93], [.93, .07], [.07, .93]])
    conditional = SoftIdentitySessionRisk(2, 2, 'cpu')
    for _ in range(40):
        conditional.loss(torch.tensor([1., -.5, -.5, 1.]), torch.zeros(4), groups, probabilities)
    weights = conditional.identity_weights(groups, probabilities)
    assert weights[0] > weights[1] and weights[3] > weights[2]
    torch.testing.assert_close(weights.reshape(2, 2).sum(1), torch.full((2,), 2.))

    practical = torch.zeros(4, requires_grad=True)
    keep = torch.zeros(4, requires_grad=True)
    conditional.loss(practical, keep, groups, probabilities).backward()
    torch.testing.assert_close(keep.grad[0], keep.grad[1])
    torch.testing.assert_close(keep.grad[2], keep.grad[3])
    assert practical.grad[0] > practical.grad[1] and practical.grad[3] > practical.grad[2]


def test_control_reuses_exact_panel_and_fit_budget(tmp_path):
    rt = dict(dataset='lora', project=str(tmp_path))
    expected = run.panel(rt)
    folder = tmp_path / 'runs' / run.RUNS['lora']
    folder.mkdir(parents=True)
    write(folder / 'panel.json', expected)
    assert run.control_panel(rt) == expected
    control, treatment = run.control_expected('lora'), run.expected('lora')
    for field in ('seed', 'steps', 'train_batch', 'source_sessions', 'source_U', 'parent'):
        assert control[field] == treatment[field]
    assert control['grouping'] == 'source_receiver_acquisition_session'
    write(folder / 'panel.json', {**expected, 'receiver': 'rtl_8'}, exclusive=False)
    with pytest.raises(ValueError, match='unchanged'):
        run.control_panel(rt)
