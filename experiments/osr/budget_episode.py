"""Equal-size in-roster / omitted-transmitter episodes. No query batch statistics."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

from .budget_density import packet,kernels,train,apply
from .oscillator_verifier import measure
from .budget_interface import STAGES
from experiments.pamf_phase2_practical.io import require,read

PRIMARY='episode'
ARMS=(PRIMARY,'relative','held_views','absolute','no_clock','r244','stable_or_episode',
      'delayed_or_episode','stable_update','stable_all','anchor_lr')
FORMAT='paired-omission-v1'
REFERENCE='20261230-phase2-osr-aligned-wisig-s2026092701-r243'


def clock(v):
    x=v[0]
    y,w=measure(np.stack([x.real,x.imag],axis=1))
    return np.column_stack((y[:,0],w[:,0,0].clip(1.e-10)))


def evidence(q,s):
    v=kernels(q,s)
    a,b=clock(q),clock(s)
    df=a[:,None,0]-b[None,:,0]
    noise=a[:,None,1]+b[None,:,1]
    # Bound the contribution of tiny estimated carrier-error variances.
    frequency=np.sqrt(noise/(noise+df*df))
    uncertainty=(2*np.sqrt(a[:,None,1]*b[None,:,1])/noise)**.5
    return np.concatenate((v[:,:,[0,1,2,3,4,5,6,7,9]],
                           (frequency*uncertainty)[:,:,None]),axis=2)


def omit(x,index):
    i=np.arange(x.shape[1])
    keep=i[None]!=index[:,None]
    return x[keep].reshape(len(x),len(i)-1,*x.shape[2:])


def summaries(v):
    """Use only a packet's own enrollment scores as a background."""
    avg=v.mean(2)
    q75=np.partition(v,-4,axis=2)[:,:,-4:].mean(2)
    center=v.mean((1,2),keepdims=True)
    sd=np.sqrt(((v-center)**2).mean((1,2),keepdims=True)+1.e-12)
    z=(v-center)/sd
    a=z.mean(2)
    peak=np.partition(z,-4,axis=2)[:,:,-4:].mean(2)
    # The other branches nominate a device. This branch never sees its own nomination.
    proposal=a+peak
    count=proposal.shape[1]
    held=(proposal.sum(2,keepdims=True)-proposal).argmax(axis=1)
    vote=np.take_along_axis(proposal,held[:,None,:],axis=1)[:,0]
    winner=proposal.mean(2).argmax(1)
    shared=proposal[np.arange(len(v)),winner]
    agreement=(held==winner[:,None]).mean(1)
    # Cross-modal support alignment within a transmitter, conditional on measured precision.
    centered=z-z.mean(2,keepdims=True)
    align=(centered[:,:,:,:-1]*centered[:,:,:,-1:]).mean(2)
    ua=(centered[:,:,:,:-1]**2).sum(2)
    ub=(centered[:,:,:,-1:]**2).sum(2)
    association=align.sum(1)*v.shape[2]*np.sqrt(v.shape[2]-1)/np.sqrt((ua*ub).sum(1)+1.e-9)
    ordered=np.sort(proposal.mean(2),axis=1)
    gap=ordered[:,-1]-ordered[:,-2]
    mass=logsumexp(proposal.mean(2),axis=1)-np.log(count)
    absolute=np.column_stack((avg.max(1),q75.max(1)))
    relative=np.column_stack((a.max(1),peak.max(1),gap,ordered[:,-1],mass))
    complementary=np.column_stack((vote,shared,agreement,association))
    return relative,complementary,absolute


def fields(v):
    r,h,a=summaries(v)
    # Rebuild selection without the oscillator. Do not reuse its winning indices.
    r0,h0,_=summaries(v[:,:,:,:-1])
    return (np.column_stack((r,h)),r,h,a,np.column_stack((r0,h0[:,:2*(v.shape[-1]-1)+1])))


def trials(G,n):
    y=np.repeat(np.arange(n),20)
    for fold in range(5):
        valid=np.arange(len(y))%5==fold
        label=y[valid]
        x=G[valid][:,~valid].reshape(-1,n,16,G.shape[-1])
        # For a positive episode remove an unrelated identity instead of keeping N classes.
        other=(label+1+np.arange(len(label))%(n-1))%n
        yield omit(x,other),omit(x,label)


def fit(G,n):
    pairs=list(trials(G,n))
    x=np.concatenate([r for p in pairs for r in p])
    y=np.concatenate([np.full(len(r),j==0) for p in pairs for j,r in enumerate(p)])
    return tuple(train(t,y) for t in fields(x))


def frozen_control(c,runs,model,ids):
    """Matched historical all-name OSR tables for the original K5 sub-gallery only."""
    require(c['historical_control']==REFERENCE,'Wrong locked OSR comparison')
    n=len(model.names)
    if n==8:
        return None
    require(n in STAGES,'Unexpected prefix')
    parent=runs/REFERENCE/'osr'
    d=read(parent/'complete.json')
    require(d['module']=='aligned-delayed-group-v1' and not d['query_fit'] and not d['truth_read']
            and (d['parent'],d['model_seed'],d['recovery_run'])==(c['parent'],c['seed'],c['recovery_run']),
            'Unmatched historical OSR reference')
    sid=f'osr-crop24-r97-k5-c{n}'
    with np.load(parent/f'state-{n}.npz',allow_pickle=False) as f:
        require(tuple(f['names'])==model.names and str(f['split'])==sid and
                np.array_equal(f['ids'],np.array(model.ids).reshape(n,20)[:,:5].ravel()),
                'These are not the registered K5 records')
    with np.load(parent/f'choices-{n}.npz',allow_pickle=False) as f:
        require(tuple(f['names'])==model.names and str(f['split'])==sid
                and str(f['space'])==d['module'] and np.array_equal(ids,f['ids']),'Wrong packet binding')
        order=f['arms'].tolist()
        ix=[order.index(k) for k in ('locked_history_paired','locked_dgroup_delayed')]
        result=f['scores'][:,:,ix]
    require(result.shape==(len(ids),n,2) and np.isfinite(result).all(),'Bad control scores')
    return result


@dataclass(frozen=True)
class Detector:
    names: tuple
    ids: tuple
    gallery: tuple
    space: str
    parameters: tuple

    @classmethod
    def fit(cls,names,ids,bank,space):
        names,ids=tuple(names),tuple(ids)
        n=len(names)
        v=packet(bank)
        require(n in STAGES and len(ids)==len(v[0])==len(set(ids))==20*n and len(set(names))==n,
                'Unmatched enrollment')
        return cls(names,ids,v,space,fit(evidence(v,v),n))

    def score(self,v,proposal,reference,*,space,historical=None):
        n=len(self.names)
        require(space==self.space and proposal.shape==(len(v[0]),n)
                and np.isfinite(proposal).all() and reference.shape==(len(v[0]),),'Wrong input')
        g=evidence(v,self.gallery).reshape(len(v[0]),n,20,-1)
        z=[apply(x,w) for x,w in zip(fields(g),self.parameters,strict=True)]
        if historical is None:
            require(n==8,'Missing matched historical controls')
            stable=delayed=max_all=z[0]
            combined=z[0]
        else:
            require(historical.shape==(len(v[0]),n,2) and n!=8,'Mistimed legacy state')
            order=np.asarray(sorted(range(n),key=lambda i:self.names[i]))
            choice=order[proposal[:,order].argmax(1)]
            stable,delayed=historical[np.arange(len(v[0])),choice].T
            max_all=historical[:,:,0].max(1)
            combined=stable+np.tanh(.5*z[0])
        result=np.column_stack((*z,reference,stable,delayed,combined,max_all,z[0]))
        require(np.isfinite(result).all(),'Nonfinite membership')
        return result,g.mean((2,3))

    def save(self,path):
        with Path(path).open('xb') as stream:
            np.savez(stream,names=self.names,ids=self.ids,space=self.space,format=FORMAT,
                     **{f'w{i}':w for i,w in enumerate(self.parameters)})

    @classmethod
    def load(cls,path,names,ids,bank,space):
        with np.load(path,allow_pickle=False) as f:
            require(tuple(names)==tuple(f['names']) and tuple(ids)==tuple(f['ids']) and
                    str(f['format'])==FORMAT and str(f['space'])==space and len(ids)==len(bank[0]),
                    'Wrong snapshot')
            return cls(tuple(names),tuple(ids),packet(bank),space,tuple(f[f'w{i}'] for i in range(5)))
