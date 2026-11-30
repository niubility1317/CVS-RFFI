import pytest
import torch

from experiments.pamf_lora_main import shared_balanced_prior_gain as method
from experiments.pamf_lora_main import shared_gain_subspace_score as scoring


def test_dose_equalizes_only_confident_impaired_source_classes():
    labels = torch.tensor([0,0,0,0,1,1,2,2,2,2])
    known = torch.tensor([1,1,1,0,1,1,1,1,0,1],dtype=torch.bool)
    clean = torch.tensor([0,1,0,0,0,0,0,0,0,0],dtype=torch.bool)
    draw = lambda: method.balanced_draws(labels,known,clean,3,12,torch.Generator().manual_seed(31))
    indices, groups = draw()
    assert torch.equal(indices,draw()[0])
    assert torch.equal(torch.bincount(labels[indices]),torch.tensor([4,4,4]))
    assert known[indices].all() and not clean[indices].any()
    assert [len(group) for group in groups]==[2,2,3]


def test_balance_rejects_absent_registered_pseudo_class():
    labels = torch.tensor([0,0,2,2])
    known = torch.ones_like(labels,dtype=torch.bool)
    clean = torch.zeros_like(labels,dtype=torch.bool)
    with pytest.raises(ValueError,match='Every registered pseudo-class'):
        method.balanced_draws(labels,known,clean,3,12,torch.Generator())


def test_retention_prevents_protected_flip_and_repair_rewards_other_packet():
    reference = torch.ones((2,256),dtype=torch.complex64)
    labels = torch.zeros(2,dtype=torch.int64)
    known = torch.ones(2,dtype=torch.bool)
    quiet = torch.zeros(2,dtype=torch.bool)
    baseline = torch.tensor([.6,-.6])

    def risk(logits, accepted=known):
        return method.paired_source_loss(logits,reference,reference,reference,labels,accepted,baseline,quiet)

    anchor_logits = torch.tensor([[.6,0.],[-.6,0.]])
    repaired = torch.tensor([[.6,0.],[.5,0.]])
    harmful = torch.tensor([[-.2,0.],[.5,0.]])
    assert risk(repaired)<risk(anchor_logits)<risk(harmful)
    logits = harmful.clone().requires_grad_(True)
    risk(logits,torch.tensor([True,False])).backward()
    assert logits.grad[0,0]<0
    assert torch.equal(logits.grad[1],torch.zeros(2))


def test_scoring_with_another_runs_freeze_never_opens_truth(tmp_path):
    method.write(tmp_path/'state.json',dict(run_id=method.inline.RUN,status=method.base.COMPLETE,
        datasets=list(method.base.ROWS),views=list(method.base.VIEWS),target_truth_read=False))
    with pytest.raises(ValueError,match='Both blind matrices must freeze'):
        scoring.frozen_pair(tmp_path,method.PANEL)
