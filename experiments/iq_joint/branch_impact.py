"""Learn candidate-specific branch effects. All inference inputs come from one IQ burst."""
import torch
from torch import nn
from torch.nn import functional as F
from panel import IMPACT_ARMS as ARMS
from candidate_benefit import choose
from coordinate_fusion import Recovery as Coordinate,orientation,SPECTRAL
from pair_rank import RankHead
from local_step import describe,combine
from risk_field import FoldLinear,FOLDS
from iq_inverse import power

COUNT=12
WIDTH=22
BRANCHES=((),(0,),(1,),(0,1,2,3))


def first(key):
    if key not in ARMS:
        raise ValueError("Unknown impact policy")
    return ARMS[min(9,ARMS.index(key)//3*3)]


def group(key):
    i=ARMS.index(first(key))
    return ARMS[i:i+(4 if i==9 else 3)]


class Library(nn.Module):
    """All original restricted PR decisions share a common TC1 and four local editors."""
    def __init__(self,n):
        super().__init__()
        self.unit=Coordinate("CFX1",n)
        self.others=nn.ModuleList(RankHead(k) for k in SPECTRAL[1:])
        self.eval().requires_grad_(False)

    def forward(self,y):
        waves,ctx,local=self.unit.spectral(y)
        z=waves[:,0]
        spectra=torch.stack([choose(waves,m.choice(ctx,local))-z for m in
                             [self.unit.rank,*self.others]],1).mean(1)
        raw=torch.stack([m(y,z)[0]-z for m in self.unit.edits],1)
        x,delta=describe(y,z,raw)
        options=[]
        for i,head in enumerate(self.unit.heads):
            state=head(x)
            for j in (1,3):
                options.append(head.allocate("LSA"+str(4*i+j),*state))
        d=combine(z,delta,torch.stack(options).mean(0))-z
        p=orientation(y,z)[0]
        prior=z+(1.-p)*spectra+p*d
        tr=waves[:,1:5]
        candidates=torch.cat((tr,torch.stack((z+d,z+2*d),1),tr+d[:,None],
                              (z-spectra+.5*d)[:,None],prior[:,None]),1)
        return z,candidates


def compact(x):
    # Original 8 time x 8 frequency grid, adjacent time and frequency pairs pooled.
    return x.reshape(*x.shape[:-1],4,2,4,2).mean((-3,-1)).flatten(-2)


def features(y,z,candidates):
    change=candidates-z[:,None]
    cells,_=describe(y,z,change)
    x=compact(cells.transpose(2,3)).transpose(2,3)
    axis=torch.linspace(-1,1,4,device=y.device)
    position=torch.stack(torch.meshgrid(axis,axis,indexing="ij"),2).reshape(1,1,16,2)
    active=(power(change).sum(2)>0).float()[:,:,None,None]
    return torch.cat((x,position.expand(len(y),COUNT,-1,-1),active.expand(-1,-1,16,1)),3)


class Impact(nn.Module):
    """One set of weights for all candidates within each receiver fold."""
    def __init__(self):
        super().__init__()
        self.encode=nn.Sequential(FoldLinear(WIDTH,48),nn.SiLU(),FoldLinear(48,32),nn.SiLU())
        self.mix=nn.Sequential(FoldLinear(96,48),nn.SiLU(),FoldLinear(48,34))
        self.effect=nn.Sequential(FoldLinear(96,64),nn.SiLU(),FoldLinear(64,12))
        self.score=nn.Sequential(FoldLinear(108,64),nn.SiLU(),FoldLinear(64,1))

    def forward(self,x):
        n=len(x)
        a=x.flatten(0,2)
        h=self.encode(a[None].expand(FOLDS,-1,-1)).reshape(FOLDS,n,COUNT,4,4,32)
        x2=torch.cat((h,h.mean(3,True).expand_as(h),h.mean(4,True).expand_as(h)),5)
        v=self.mix(x2.flatten(1,4)).reshape(FOLDS,n,COUNT,16,34)
        local,weight,noise=v.split((32,1,1),4)
        template=torch.cat((local.mean(3),(local*weight.softmax(3)).sum(3),local.amax(3)),3)
        pooled=template.flatten(1,2)
        impact=self.effect(pooled).tanh()
        score=self.score(torch.cat((pooled,impact),2)).reshape(FOLDS,n,COUNT)
        valid=x[None,:,:,0,-1]
        return score*valid,impact.reshape(FOLDS,n,COUNT,4,3)*valid[...,None,None],noise[...,0].mean(2)


def loss_function(key,output,gain,branch,noise,rx):
    which=BRANCHES[ARMS.index(first(key))//3]
    pred,estimate,fraction=output
    delta=pred-gain[None]
    loss=delta.square().mean(2)+.02*(fraction.sigmoid()-noise[None]).square().mean(2)
    # Pairwise regret compares measured gains on the exact same packet.
    i,j=torch.triu_indices(COUNT,COUNT,1,device=pred.device)
    change=gain[:,i]-gain[:,j]
    rank=(pred[:,:,i]-pred[:,:,j])/.12
    order=F.softplus(rank)-(change/.12).sigmoid()[None]*rank
    loss=loss+.12*((.02+change.abs())[None]*order).mean(2)
    if which:
        diff=estimate[:,:,:,list(which)]-branch[None,:,:,list(which)]
        loss=loss+.15*diff.square().mean((2,3,4))
    keep=(rx[None]!=torch.arange(FOLDS,device=rx.device)[:,None]).float()
    return ((loss*keep).sum(1)/keep.sum(1).clamp_min(1)).sum()


def decision(key,scores):
    # Index 0 is exact TC1, 12 is the equal mean of four coordinate policies.
    i=ARMS.index(key)
    prior=torch.zeros_like(scores[0,:,0],dtype=torch.long)+COUNT
    if i==12:
        return F.one_hot(prior,COUNT+1).float()
    values=F.pad(scores,(1,0))
    if i%3==0:
        # Independent decisions, no coordinate prior among the alternatives.
        q=values[:,:,:-1]
        top=q.mean(0).masked_fill(q.amin(0)<0.,-1.e8).argmax(1)
        return F.one_hot(top,COUNT+1).float()
    diff=values[:,:,:-1]-values[:,:,-1:]
    if i%3==1:
        gain=diff.mean(0).masked_fill(diff.amin(0)<=0.,-1.e8)
        best,index=gain.max(1)
        return F.one_hot(torch.where(best>0,index,prior),COUNT+1).float()
    positive=(diff.mean(0)-diff.std(0,unbiased=False)).relu().square()
    raw=F.pad(positive,(0,1),value=.0004)
    return raw/raw.sum(1,True)


def blend(z,candidates,w):
    # Exactly preserve either reference when its weight is one.
    return (torch.cat((z[:,None],candidates),1)*w[:,:,None]).sum(1)


class Recovery(nn.Module):
    def __init__(self,key,n):
        super().__init__()
        first(key)
        self.key=key
        self.base=Library(n)
        self.head=Impact()

    def source_omissions(self):
        return ["raw","full","anchor","prior"]

    def forward(self,y,*,omit=""):
        if omit=="anchor":
            return self.base.unit.spectral.base(y)
        z,candidates=self.base(y)
        if omit=="prior" or self.key==ARMS[-1]:
            return candidates[:,-1]
        scores=self.head(features(y,z,candidates))[0]
        return blend(z,candidates,decision(self.key,scores))
