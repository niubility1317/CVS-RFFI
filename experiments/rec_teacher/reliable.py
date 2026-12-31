"""Packet-local agreement and utility. No acquisition labels in inference."""
import torch
from torch.nn import functional as F

from feature_ranking import pair_loss

EXTRA=8


def evidence(p,h,z):
    # Compare each restoration to the entire same-packet set. Invariant to class numbering.
    labels=p.argmax(2)
    top=p.amax(2)
    h=F.normalize(h,dim=2)
    cosine=(h@h.transpose(1,2)).clamp(-1,1)
    support=p.mean(1).gather(1,labels)
    equal=(labels[:,:,None]==labels[:,None,:]).float()
    strength=(equal*top[:,None]).mean(2)
    weighted=(equal*cosine).sum(2)/equal.sum(2)
    l2=(z-z[:,:1]).abs().square().mean(-1)/z[:,:1].abs().square().mean(-1).clamp_min(1.e-9)
    return torch.stack((support,strength,weighted,cosine.amin(2),cosine.mean(2),
                        cosine.std(2,unbiased=False),l2.log1p(),top-support),2)


def risk(arm,score,aux,weight):
    good,dist,spread=aux.unbind(-1)
    base=pair_loss("RANK",score,aux[:,:,:2],weight)
    criterion=dist+.5*spread
    if arm=="TAIL":
        # Worst replay of this packet under this same action, not another packet's feature.
        tail=criterion.reshape(-1,4,criterion.size(1))[:,1:].amax(1)
        criterion=.5*criterion+.5*tail.repeat_interleave(4,0)
    if arm=="TIE":
        # Prefer the closer fingerprint only when the soft or hard identity targets agree.
        return pair_loss("TIE",score,torch.stack((good,criterion),2),weight)
    cost=base+.5*pair_loss("FEATURE",score,torch.stack((good,criterion),2),weight)
    if arm in ("VALUE","GUARD"):
        advantage=good-good[:,:1]
        relative=(criterion[:,:1]-criterion)/(.02+criterion[:,:1]+criterion)
        target=advantage+.25*relative
        if arm=="GUARD":
            target=target-.5*F.relu(-advantage)
        residual=F.smooth_l1_loss((score-score[:,:1]).tanh(),target.clamp(-1,1),
                                  beta=.2,reduction="none")
        cost=cost+.75*(residual.mean(1)*weight).sum()/weight.sum().clamp_min(1.e-6)
    return cost


def grouped_examples(x,aux,weights,rx):
    """Keep source packets intact. Build the five index lists once for all policies."""
    count=(rx[:,None]==torch.arange(5,device=rx.device)).sum(0)
    counts=count.repeat(6,1)
    counts[1:].fill_diagonal_(0)
    rows=[(x,aux,weights)]
    for k in range(5):
        keep=torch.where(rx!=k)[0]
        rows.append(tuple(v.index_select(0,keep) for v in (x,aux,weights)))
    return rows,counts


def joint_loss(gate,folds):
    rows,counts=folds
    gate.exposure.add_(counts)
    losses=[risk(gate.variant,net(x),aux,w) for net,(x,aux,w) in zip(gate.nets,rows)]
    return sum(losses)
