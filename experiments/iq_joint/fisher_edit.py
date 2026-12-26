"""Linearized transfer of every frozen class score to packet-local complex edits."""
import torch
from panel import FISHER_EDIT_ARMS as KEYS
from group_margin import PARENT, FOLDS, FEATURES, TERMS, COUNT, describe, edits, render, grouped
import group_margin as group
import reader_transfer as base

# Multiclass Fisher metric, retain the existing repair with an extra KL anchor.
CONFIG = dict(zip(KEYS, ((False,False),(True,False),(False,True),(True,True)),strict=True))


def group_keys(i):
    if i!=0:
        raise ValueError("One common source linearization")
    return KEYS


class Recovery(group.Recovery):
    def __init__(self,key,backbone,n):
        if key not in CONFIG:
            raise ValueError("Unknown full-score model")
        super().__init__("GMR1",backbone,n)
        self.key = key


def slopes(data,reader):
    z,basis,context = data
    delta = torch.zeros(len(z),TERMS,2,device=z.device,requires_grad=True)
    change = (torch.view_as_complex(delta)[:,:,None]*basis).sum(1)
    logits = reader(render(z,change))
    # Subtract one reference class. Any common score offset is immaterial.
    diff = logits[:,:-1]-logits[:,-1:]
    fields = []
    for i in range(diff.shape[1]):
        g, = torch.autograd.grad(diff[:,i].sum(),delta,retain_graph=i+1<diff.shape[1])
        fields.append(g.flatten(1))
    fields.append(torch.zeros_like(fields[0]))
    return logits.detach(),torch.stack(fields,1).detach(),context.detach()


def design(scores,jac,context,clean,fisher):
    # Weighted centered rows give J^T (diag(p) - p p^T) J exactly.
    # Use the mean of the clean and restored distributions, not a receiver statistic.
    if fisher:
        p = .5*((scores/2.).softmax(1)+(clean/2.).softmax(1))
    else:
        p = torch.full_like(scores,1./scores.size(1))
    gap = clean-scores
    field = torch.cat((jac,gap[:,:,None]),2)
    field = (field-(field*p[:,:,None]).sum(1,True))*p.sqrt()[:,:,None]
    # Expand only after projection onto the 16 available complex-direction components.
    x = (field[:,:,:-1,None]*context[:,None,None,:]).flatten(2)
    return torch.cat((x,field[:,:,-1:]),2)


def matrices(scores,jac,context,clean,raw,rx):
    if (len(scores)!=3900 or clean.shape!=(300,scores.size(1)) or raw.shape!=scores.shape or
            rx.shape!=(300,) or not torch.equal(rx.bincount(),rx.new_full((FOLDS,),60))):
        raise ValueError("Wrong packet or class layout")
    pair = torch.arange(300,device=rx.device).repeat_interleave(6)
    index = torch.cat((pair,pair,torch.arange(300,device=rx.device)))
    reference = clean[index]
    target = reference.argmax(1)
    # Only penalize loss of decisions that were already supported by the backbone.
    keep = scores.argmax(1)==target
    repair = keep & (raw.argmax(1)!=target)
    penalty = keep.float()+repair.float()
    penalty[3600:] = 0.
    weight = reference.softmax(1).amax(1)
    weight[3600:] = 3.
    stats = {}
    for fisher in (False,True):
        a = design(scores,jac,context,reference,fisher)
        a[3600:,:,-1] = 0.
        grams,anchors = [],[]
        for r in range(FOLDS):
            take = rx[index]==r
            x = a[take]
            # FP64 for the linear solves, FP32 GEMMs with TF32 off for block summaries.
            main = (x*weight[take,None,None].sqrt()).flatten(0,1)
            first,second = x[:360],x[360:720]
            diff = (first-second).flatten(0,1)
            guard = (x*penalty[take,None,None].sqrt()).flatten(0,1)
            guard[:,-1] = 0.
            grams.append((main.T@main+.5*(diff.T@diff)).double())
            anchors.append((guard.T@guard).double())
        stats[fisher] = torch.stack(grams),torch.stack(anchors)
        del a
    return torch.stack([stats[f][0]+(stats[f][1] if guard else 0.)
                        for f,guard in CONFIG.values()])


def solve(total,n):
    if total.shape!=(4,FOLDS,COUNT+1,COUNT+1) or not total.isfinite().all():
        raise ValueError("Bad Fisher statistics")
    return {k:base.solve(total[i],n) for i,k in enumerate(KEYS)}
