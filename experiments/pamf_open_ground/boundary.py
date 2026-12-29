"""Open training on labeled source episodes and separately generated hardware families."""
import numpy as np
import torch
from torch.nn import functional as F

from .source import simulate, require
from .synthetic import DifferenceEpisodes, energy_loss
from .worker import SCENES

RADIO_SEED=2026122940
SLOPE=40.
# Pull genuine real scores, reject the strongest other real device,
# preserve a hardware difference, and suppress a high virtual nonmember score.
WEIGHTS={"bmatch":[0.005,0.005,0,0],"brepel":[0.005,0.015,0,0],"benergy":[0.005,0.005,0.005,0],"bguard":[0.005,0.005,0.005,0.01],"bflip":[0.005,0.005,0.005,0.01],"bwide":[0.005,0.005,0.005,0.03],"bonly":[0.005,0.005,0,0.01],"bstrong":[0.005,0.005,0.02,0.03]}
ROWS=list(WEIGHTS)
COLUMNS=['genuine','rival','unique','virtual_outside','pull','repel','energy','outside','weighted_loss']


def plan(steps=666):
    require(steps>0 and steps%6==0,'Expected balanced scene cycles')
    rng=np.random.default_rng(RADIO_SEED)
    pairs=[(i,j) for i in range(15) for j in range(15)
           if i//3!=j//3 and i%3!=j%3]
    result=[]
    while len(result)<steps:
        count=min(111,(steps-len(result))//6)
        cycle=[]
        for s in range(6):
            for ix in rng.permutation(len(pairs))[:count]:
                a,b=pairs[ix]
                cycle.append((s,a,b,int(rng.integers(2)),int(rng.integers(2)),rng.permutation(5)[:3]))
        rng.shuffle(cycle)
        result.extend(cycle)
    return result


def slots():
    return np.random.default_rng(RADIO_SEED+1).permutation(70)[:60].reshape(6,10)


def pack(bank,item):
    s,a,b,g,h,p=item
    support=bank[s,a,:,g].flatten(0,1)
    query=bank[s,b,:,h][:,p.tolist()].flatten(0,1)
    return torch.cat((support,query))


def real_bank(x,order,rx,day,ids):
    require(order.shape==(15,6,70) and len(ids)==len(x)==6300,'Only the original labeled F0 pool')
    selection=slots()
    banks=[]
    for s,scene in enumerate(SCENES[1:]):
        positions=order[:,:,selection[s]].ravel()
        iq=simulate(x,positions,rx,day,ids,scene,training_seed=RADIO_SEED)
        banks.append(iq.reshape(15,6,2,5,2,256))
    return np.stack(banks)


class BoundaryEpisodes:
    def __init__(self,mode,source,steps=666):
        self.plan=plan(steps)
        self.real=torch.utils.dlpack.from_dlpack(real_bank(*source)).cuda()
        self.virtual=None
        if any(WEIGHTS[mode][2:]):
            self.virtual=DifferenceEpisodes('dcrossflip' if mode=='bflip' else 'dcross')

    def batch(self,i):
        pieces=[pack(self.real,self.plan[i])]
        if self.virtual is not None:
            pieces.append(self.virtual.batch(i))
        return torch.cat(pieces)


def scores(z):
    require(z.shape==(48,160),'Expected six devices with five supports and three probes')
    vectors=F.normalize(z,dim=-1)
    proto=F.normalize(vectors[:30].reshape(6,5,160).mean(1),dim=-1)
    s=(vectors[30:]@proto.T).reshape(6,3,6)
    genuine=s.diagonal(dim1=0,dim2=2).T
    rival=s.masked_fill(torch.eye(6,device=z.device,dtype=torch.bool)[:,None,:],-torch.inf).amax(2)
    return genuine,rival


def boundary_loss(z,mode,tau):
    w=WEIGHTS[mode]
    require(z.shape==((120 if any(w[2:]) else 48),160),'Incorrect real or synthetic exposure')
    g,b=scores(z[:48])
    pull=F.softplus(SLOPE*(tau-g)).mean()
    repel=F.softplus(SLOPE*(b-tau)).mean()
    unique=((g>=tau)&(b<tau)).float().mean()
    energy=outside=u=z.new_zeros(())
    if w[2]:
        energy,_=energy_loss(z[48:],'eratio')
    if w[3]:
        # First six synthetic radios in the episode constitute the whole gallery.
        # Their six siblings have no entry. For the sign control the probe roles swap.
        v=F.normalize(z[48:],dim=-1)
        known=F.normalize(v[:30].reshape(6,5,160).mean(1),dim=-1)
        u=(v[66:]@known.T).amax(1)
        outside=F.softplus(SLOPE*(u-tau)).mean()
    extra=w[0]*pull+w[1]*repel+w[2]*energy+w[3]*outside
    stats=torch.stack([g.mean(),b.mean(),unique,u.mean(),pull,repel,energy,outside,extra])
    return extra,stats.detach()
