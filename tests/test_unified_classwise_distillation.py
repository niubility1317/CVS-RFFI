import torch

from experiments.pamf_action_restore.operators import Action
from experiments.pamf_lora_main import unified_classwise_distillation as method


def test_dual_teacher_masks_use_clean_for_repairs_and_anchor_for_retention():
    logits = torch.zeros(4, 3, requires_grad=True)
    clean = torch.tensor([[9., 0., 0.], [8., 0., 7.], [8., 0., 0.], [8., 0., 0.]], requires_grad=True)
    anchors = torch.tensor([[0., 8., 0.], [8., 7., 0.], [0., 0., 8.], [0., 8., 0.]], requires_grad=True)
    labels = torch.zeros(4, dtype=torch.long)
    accepted = torch.tensor([True, True, True, False])
    baseline = torch.tensor([-1., 1., -1., -1.])
    quiet = torch.tensor([False, False, True, False])
    loss = method.source_decision_loss(logits, clean, anchors, labels, accepted, baseline, quiet)
    loss.backward()
    assert loss>0 and torch.isfinite(logits.grad).all()
    assert logits.grad[0].argmin()==0
    assert logits.grad[1, 1]<logits.grad[1, 2]
    assert logits.grad[2].argmin()==2
    assert torch.equal(logits.grad[3], torch.zeros(3))
    assert clean.grad is None and anchors.grad is None


def test_classwise_risk_prioritizes_higher_group_even_when_that_group_is_smaller():
    per_row = torch.tensor([.1, .1, 2.], requires_grad=True)
    labels = torch.tensor([0, 0, 1])
    chosen = torch.tensor([True, True, True])
    risk = method.classwise_risk(per_row, labels, chosen, classes=4)
    risk.backward()
    assert 1.05<risk<2
    assert per_row.grad[2]>per_row.grad[:2].sum()
    assert method.classwise_risk(per_row.detach(), labels, ~chosen, classes=4)==0


def test_optional_clean_logits_leave_existing_source_replay_columns_intact(monkeypatch):
    inline = method.wave.inline
    monkeypatch.setattr(inline, 'DEVICE', 'cpu')
    monkeypatch.setattr(inline, 'as_complex', lambda value: value)
    clean = torch.ones(2, 256, dtype=torch.complex64)
    observed = .4*clean
    quiet = torch.tensor([False, True])
    nominal = Action(torch.ones(2, 1, dtype=clean.dtype), clean, torch.zeros_like(clean))
    encoder = lambda iq, _: (iq, nominal)
    reader = lambda iq: torch.stack((10*iq.real.mean(-1), torch.zeros(len(iq))), dim=1)
    original = inline.encode_source_pairs(
        clean, observed, quiet, 'wisig', None, reader, include_anchor_logits=True, encoder=encoder)
    with_teacher = inline.encode_source_pairs(
        clean, observed, quiet, 'wisig', None, reader, include_anchor_logits=True,
        include_clean_logits=True, encoder=encoder)
    assert torch.equal(with_teacher[0], reader(clean))
    assert all(torch.equal(x, y) for x, y in zip(original, with_teacher[1:], strict=True))
