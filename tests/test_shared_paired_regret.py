import torch

from experiments.pamf_lora_main.shared_paired_regret import (
    PairedRegret, advantage, calibrate, choose, paired_loss,
)
from experiments.pamf_lora_main.shared_posterior_risk import CHOICES, FEATURES


def test_outcome_probabilities_keep_same_class_ineligible():
    logits = torch.tensor([[[0.,3.,0.], [0.,0.,3.], [3.,0.,0.]],
                           [[0.,0.,3.], [0.,3.,0.], [3.,0.,0.]]], requires_grad=True)
    eligible = torch.tensor([[True,False,False], [True,False,True]])
    correct = torch.tensor([[False,True,False,False], [True,False,True,False]])
    assert choose(advantage(logits), eligible, 0.).tolist()==[1,0]
    loss = paired_loss(logits, correct, eligible)
    loss.backward()
    assert logits.grad[0,0,1] < 0 and logits.grad[1,0,2] < 0
    assert not logits.grad[0,2].any()
    assert PairedRegret()(torch.zeros(2,CHOICES,FEATURES)).shape==(2,CHOICES-1,3)


def test_source_calibration_protects_clean_and_can_retain_anchor():
    risks = torch.zeros(7,3)
    risks[:,0] = torch.tensor([.07,.07,.07,.02,.04,.02,.01])
    different = torch.ones_like(risks, dtype=torch.bool)
    hits = torch.tensor([[0,1,0,0]]*3+[[1,0,0,0]]*4, dtype=torch.bool)
    clean = torch.tensor([False,False,False,False,True,False,False])
    urban = torch.tensor([True,True,True,True,False,False,False])
    threshold, rows = calibrate(risks,different,hits,clean,urban)
    assert threshold==.05 and rows[0]['clean_net']==-1
    assert choose(risks,different,threshold).tolist()==[1,1,1,0,0,0,0]
    threshold, _ = calibrate(risks,different,~hits,clean,urban)
    assert threshold==1.
