import torch

from experiments.cric_dura_comparison.io import write
from experiments.pamf_lora_main import dura_real_gain_source_session_risk_run as run
from experiments.pamf_lora_main.dura_real_gain_source_session_risk import SessionRisk, packet_excess


def test_session_regret_weights_repeated_source_losses_and_skips_absent_session():
    module = SessionRisk(3, 'cpu')
    groups = torch.tensor([0, 1])
    for _ in range(35):
        module.loss(torch.tensor([.8, -.4]), groups)
    assert module.mean[0] > 0
    assert module.mean[1] < 0
    assert module.mean[2] == 0
    risk = torch.zeros(2, requires_grad=True)
    module.loss(risk, groups).backward()
    assert risk.grad[0] > risk.grad[1] > 0
    torch.testing.assert_close(risk.grad.sum(), torch.ones(()))


def test_excess_risk_is_zero_at_the_same_frozen_source_decisions():
    scores = torch.randn(3, 1, 5, 6)
    teacher = torch.randn(5, 6)
    torch.testing.assert_close(packet_excess(scores, teacher, scores), torch.zeros(5))


def test_lora_selects_a_new_panel_within_the_registered_receiver(tmp_path):
    folder = tmp_path / 'runs' / run.LORA_PREVIOUS
    folder.mkdir(parents=True)
    write(folder / 'panel.json', dict(receiver=run.RECEIVERS['lora'], status='FIXED_BEFORE_PREDICTION',
                                     blind_order_indices=list(range(800))))
    panel = run.select_panel(dict(dataset='lora', project=str(tmp_path)))
    assert panel == run.select_panel(dict(dataset='lora', project=str(tmp_path)))
    assert len(set(panel['blind_order_indices'])) == 800
    assert all(800 <= row < 2000 for row in panel['blind_order_indices'])
