"""Rank waveform alternatives against abstention. No receiver metadata in prediction."""
import torch
from torch import nn
from torch.nn import functional as F

from candidate_benefit import Proposals,choose
from panel import PAIR_RANK_ARMS as ARMS
from risk_field import FOLDS,FoldLinear


def design(key):
    if key not in ARMS:
        raise ValueError("Unknown ranking policy")
    i=ARMS.index(key)
    return bool(i&8),bool(i&4),bool(i&2),bool(i&1)


def origin(key):
    design(key)
    return ARMS[ARMS.index(key)&~3]


def values(target,flip):
    # BQ target holds teacher confidence times positive/negative KL change and label flips.
    gain=target[...,0]-target[...,1]
    if flip:
        gain=.4*gain+.6*(target[...,2]-target[...,3])
    return torch.cat((torch.zeros_like(gain[:,:1]),gain),1)


def worst_harm(regret,groups,keep):
    # No gradients or normalization through the excluded source receiver.
    weights=keep[:,:,None]*groups[None]
    mass=weights.sum(1)
    # Partial pooling toward zero prevents a tiny group dominating the batch.
    harm=(weights*regret[:,:,None]).sum(1)/(mass+2.)
    return harm.amax(1).relu()


def objective(pred,target,rx,teacher,robust,flip):
    v=values(target,flip)
    i,j=torch.triu_indices(9,9,offset=1,device=v.device)
    delta=v[:,i]-v[:,j]
    # Ties have target 1/2. A large gap has more influence, in either direction.
    pref=(delta/.12).sigmoid()
    w=.05+delta.abs()
    score=torch.cat((torch.zeros_like(pred[:,:,:1]),pred),2)
    pair=score[:,:,i]-score[:,:,j]
    bce=F.softplus(pair)-pref[None]*pair
    error=(w[None]*bce).mean(-1)
    keep=rx[None]!=torch.arange(FOLDS,device=rx.device)[:,None]
    avg=(error*keep).sum(1)/keep.sum(1).clamp_min(1)
    if robust:
        # Expected excess loss over TC1, not classification loss on a known TX.
        regret=-(score.softmax(-1)*v[None]).sum(2)
        receivers=F.one_hot(rx,num_classes=FOLDS).float()
        avg=avg+.5*(worst_harm(regret,receivers,keep)+worst_harm(regret,teacher,keep))
    return avg.mean()


class RankHead(nn.Module):
    def __init__(self,key):
        super().__init__()
        self.robust,self.flip,self.unrestricted,self.unanimous=design(key)
        self.register_buffer("codes",torch.eye(8))
        self.context=nn.Sequential(FoldLinear(27*3,72),nn.SiLU(),FoldLinear(72,32),nn.SiLU())
        self.local=nn.Sequential(FoldLinear(7+32+8,48),nn.SiLU(),FoldLinear(48,33))
        self.output=nn.Sequential(FoldLinear(96,64),nn.SiLU(),FoldLinear(64,1))

    def forward(self,ctx,local):
        n=ctx.size(0)
        neighbors=torch.cat((ctx.roll(1,1),ctx,ctx.roll(-1,1)),-1)
        embedded=self.context(neighbors.flatten(0,1)[None].expand(FOLDS,-1,-1))
        shared=embedded.reshape(FOLDS,n,1,16,32).expand(-1,-1,8,-1,-1)
        codes=self.codes[None,None,:,None].expand(FOLDS,n,8,16,8)
        x=torch.cat((shared,local[None].expand(FOLDS,-1,-1,-1,-1),codes),-1)
        raw=self.local(x.flatten(1,3)).reshape(FOLDS,n,8,16,33)
        h,attention=raw.split((32,1),-1)
        pooled=(h*attention.softmax(3)).sum(3)
        token=torch.cat((pooled,h.mean(3),pooled-pooled.mean(2,True)),3)
        return self.output(token.flatten(1,2)).reshape(FOLDS,n,8)

    def select(self,pred,support):
        mean=pred.mean(0)
        if self.unanimous:
            mean=mean.masked_fill(pred.amin(0)<=0.,-1.e8)
        if not self.unrestricted:
            mean=mean[:,:4]
        pick=torch.cat((torch.zeros_like(mean[:,:1]),mean),1).argmax(1)
        return torch.where(support>0,pick,torch.zeros_like(pick))

    def choice(self,ctx,local):
        return self.select(self(ctx,local),ctx[:,0,-1])


class Recovery(nn.Module):
    def __init__(self,key,n):
        super().__init__()
        self.pool=Proposals(n)
        self.head=RankHead(key)

    def source_omissions(self):
        return ["raw","full","anchor"]

    def forward(self,y,*,omit=""):
        pool,ctx,local=self.pool(y)
        if omit=="anchor":
            return pool[:,0]
        return choose(pool,self.head.choice(ctx,local))
