"""Packet-only, class-permutation-invariant frozen-reader routing features."""

import math
import torch
from torch import nn


def gate_features(base_logits,parent_logits,base_wave,parent_wave):
    p=base_logits.softmax(-1);q=parent_logits.softmax(-1)
    ptop=p.topk(2,dim=-1).values;qtop=q.topk(2,dim=-1).values
    pe=-(p*base_logits.log_softmax(-1)).sum(-1)/math.log(p.shape[-1])
    qe=-(q*parent_logits.log_softmax(-1)).sum(-1)/math.log(q.shape[-1])
    diff=(p-q).abs().sum(-1)/2
    relative=(parent_wave-base_wave).abs().square().mean(-1)/(base_wave.abs().square().mean(-1)+1e-8)
    return torch.stack((ptop[:,0],ptop[:,0]-ptop[:,1],pe,qtop[:,0],qtop[:,0]-qtop[:,1],qe,diff,relative.log1p()),dim=-1)


class LearnedPacketGate(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(8,32),nn.GELU(),nn.Linear(32,1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, features):
        return self.net(features).squeeze(-1)
