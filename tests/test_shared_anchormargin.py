import torch

from experiments.pamf_lora_main.shared_fullfusion_run import source_anchor_margin
from experiments.pamf_lora_main import shared_anchormargin_run as run
from experiments.pamf_lora_main import shared_anchormargin_target as pilot
from experiments.pamf_lora_main import shared_fullfusion_target as full


def test_confident_pseudoclass_margin_penalty_and_mask():
    clean = torch.tensor([[10., 0., 0.], [0., 0., 0.]])
    anchor = torch.tensor([[3., 1., 0.], [3., 1., 0.]])
    output = torch.tensor([[2., 1., 0.], [-5., 1., 0.]], requires_grad=True)
    loss = source_anchor_margin(clean, anchor, output)
    torch.testing.assert_close(loss, torch.tensor(1.1))
    loss.backward()
    assert output.grad[0, 0] < 0 and output.grad[0, 1] > 0
    assert output.grad[1].abs().sum() == 0


def test_worker_and_target_bind_source_margin_candidate(monkeypatch):
    seen = []
    monkeypatch.setattr(run, 'read', lambda _: {})
    monkeypatch.setattr(run.base, 'fit', lambda rt, dataset, **kw: seen.append(kw))
    run.worker('ignored', 'lora')
    assert seen[0]['anchor_margin_weight'] == 1. and seen[0]['train_real']
    with pilot.target_scope():
        assert full.PARENT == pilot.PARENT and full.candidate is run
