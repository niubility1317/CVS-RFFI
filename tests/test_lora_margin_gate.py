import torch

from experiments.pamf_lora_main.dura_real_gain_margin_gate import choose_parent


def test_gate_uses_per_packet_softmax_margin_and_baseline_ties():
    baseline=torch.tensor([[3.,0.,0.],[2.,0.,0.],[0.,0.,0.]])
    parent=torch.tensor([[1.,0.,0.],[4.,0.,0.],[0.,0.,0.]])
    assert choose_parent(baseline,parent).tolist()==[False,True,False]
