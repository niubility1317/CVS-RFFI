"""Receiver-balanced protection of fragile low-urban decisions during source fitting."""

import numpy as np
import torch
from torch.nn import functional as F

from experiments.pamf_lora_main.unified_final_residual_fusion import FinalFusionContext


PROTECTION_WEIGHT = .60


def class_gap(logits, labels):
    indices = labels.expand(logits.shape[:-1])[..., None]
    selected = logits.gather(-1, indices).squeeze(-1)
    other = logits.masked_fill(F.one_hot(indices.squeeze(-1), logits.shape[-1]).bool(), -torch.inf)
    return selected - other.amax(-1)


class ReceiverLowUrbanKeep:
    """Draw one training packet per receiver, with uniform sampling over supported pseudo-classes."""

    def __init__(self, receivers, train, labels, confidence, low, strong, half, *, seed, trust):
        if receivers.shape != (len(labels),) or low.shape != (2,len(labels)) or not bool((low.sum(0)==1).all()):
            raise ValueError('Expected one low-urban observation and one source receiver per physical packet')
        self.view = low[1].long()
        rows = torch.arange(len(labels),device=labels.device)
        strong,half = strong[self.view,rows],half[self.view,rows]
        original = torch.maximum(class_gap(strong,labels),class_gap(half,labels))
        self.floor = (.75*original).clamp(0.,.5)
        self.labels = labels
        self.pools,self.counts = [],{}
        source_rx = torch.tensor(receivers.tolist(),dtype=torch.long,device=labels.device)
        eligible = train[((strong.argmax(-1)==labels) | (half.argmax(-1)==labels))[train] &
                         (confidence[train]>=trust)]
        for receiver in np.unique(receivers).tolist():
            pool,counts = [],{}
            confirmed = eligible[source_rx[eligible]==receiver]
            for category in labels[confirmed].unique().tolist():
                rows = confirmed[labels[confirmed]==category]
                ordered = rows[original[rows].argsort(stable=True)]
                fragile = np.asarray(ordered[:(len(ordered)+1)//2].cpu().tolist(),dtype=np.int64)
                pool.append(fragile)
                counts[str(category)] = int(len(fragile))
            if not pool:
                raise ValueError('No trusted low-urban endpoint in a registered source receiver')
            self.pools.append(pool)
            self.counts[str(receiver)] = counts
        self.rng = np.random.default_rng(seed)

    def draw(self):
        rows = [int(self.rng.choice(pool[self.rng.integers(len(pool))])) for pool in self.pools]
        return torch.tensor(rows,device=self.labels.device)

    def context(self, contexts, rows):
        view = self.view[rows].bool()
        values = [torch.where(view.reshape(-1,*([1]*(first.ndim-1))), second[rows], first[rows])
                  for first,second in zip(contexts[0],contexts[1],strict=True)]
        return FinalFusionContext(*values)

    def loss(self, logits, rows):
        floor = self.floor[rows]
        deficit = F.relu(floor - class_gap(logits,self.labels[rows])) / (.25 + floor)
        risk = deficit.square()
        return .5*(risk.mean() + risk.amax())
