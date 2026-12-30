"""Fit a score per physical action using the clean fingerprint only on source packets."""
import torch
from torch.nn import functional as F


def pair_loss(variant,scores,aux,weights):
    # The sign of each preference is invariant to the name of a transmitter.
    good,dist=aux.unbind(-1)
    i,j=torch.triu_indices(good.size(1),good.size(1),1,device=good.device)
    rank=good[:,i]-good[:,j]
    similarity=(dist[:,j]-dist[:,i])/(.02+dist[:,i]+dist[:,j])
    if variant=="RANK":
        pref=rank
    elif variant=="TIE":
        pref=torch.where(rank.abs()>1.e-6,rank,.35*similarity)
    elif variant=="FEATURE":
        pref=similarity
    elif variant in ("HYBRID","WAVE"):
        # U uses only feature order. Only L can override it with known identity.
        pref=torch.where((weights[:,None]==1.)&(rank.abs()>1.e-6),rank,similarity)
    else:
        raise ValueError("unknown pair loss")
    cost=F.softplus(-pref.sign()*(scores[:,i]-scores[:,j]))
    mass=weights[:,None]*pref.abs()
    return (cost*mass).sum()/mass.sum().clamp_min(1.e-6)


@torch.no_grad()
def encode(port,cpu):
    from common import ANCHOR,SIDE
    from choice import targets
    from stacked import fold_edits
    block=160 if SIDE=="wisig" else 40
    a,b,c=[torch.cuda.Event(enable_timing=True) for _ in range(3)]
    a.record()
    y,x,inv,tx,rx=[v.cuda(non_blocking=True) for v in cpu[:5]]
    z=torch.cat((x[:,None],y[inv].reshape(40,3,-1)),1).flatten(0,1)
    b.record()
    chunks=[port.parts(t) for t in z.split(block)]
    parts=tuple(torch.cat(t) for t in zip(*(d[0] for d in chunks)))
    edits=fold_edits(port.folds,parts,cpu[4].repeat_interleave(4),block)
    items=[port.features(part,q,edits[i*block:(i+1)*block],return_embedding=True)[1:]
           for i,(part,q) in enumerate(chunks)]
    feat,p,h=[torch.cat(t) for t in zip(*items)]
    # For every physical record, position 0 is clean and action 1 is original IQ.
    ref=h[::4,1].repeat_interleave(4,0)[:,None,:]
    dist=(1-F.cosine_similarity(h,ref,dim=-1)).clamp(0.,2.)
    labels,weights,groups=targets(p,tx,rx)
    if ANCHOR:
        from anchor import relations
        aux=torch.cat((labels[:,:,:1],relations(h,tx,rx)),dim=2)
    else:
        aux=torch.stack((labels[:,:,0],dist),2)
    c.record()
    data=[v.cpu() for v in (feat,aux,weights,groups)]
    return data,(a.elapsed_time(b)*.001,b.elapsed_time(c)*.001)
