"""Require an independent channel-correlation witness for extra old-device openings."""
from functools import cached_property

import numpy as np

from experiments.pamf_phase2_practical import phase_orbit
from experiments.pamf_phase2_practical.fast_transfer import to_numpy
from . import admission, conditional_recovery as prior, reciprocal_review as review
from . import registration_wccn as w, spectral, transition

VERSION='osr-branch-correlation-1'
SPACE='pamf-f0-2701-r69-stf-time-pa-correlation-v1'
ARMS=('quartet','peak_event','weighted','renew_event',
      'conditional_event','time_event','pa_event','bilinear_event')
PRIMARY='bilinear_event'
T,P=72,64
BLOCKS=(T*(T-1)//2,P*(P-1)//2,T*P)
WIDTH=sum(BLOCKS)
DEPTH=spectral.DEPTH+(2*WIDTH+319)//320


def correlations(time,pa):
    """Each block uses only the 64 positions in one packet and one phase view."""
    import torch
    if time.shape!=(len(time),T,64) or pa.shape!=(len(time),P,64):
        raise ValueError('Wrong frozen time/PA activation shape')
    a=torch.cat((time,pa),dim=1).float()
    a=torch.nn.functional.normalize(a-a.mean(2,keepdim=True),dim=2,eps=1e-8)
    gram=torch.bmm(a,a.transpose(1,2))
    i,j=torch.triu_indices(T,T,offset=1,device=a.device)
    u,v=torch.triu_indices(P,P,offset=1,device=a.device)
    return torch.cat((gram[:,i,j],gram[:,T+u,T+v],gram[:,:T,T:].flatten(1)),dim=1)


def encode(reader,iq,device,batch,*,descriptor=correlations,width=WIDTH,reducer=None):
    """One set of hooks for this forward, leaving the PAMF output untouched."""
    import torch
    time,pa=[],[]
    def aggregate(phases):
        if len(time)!=8 or len(pa)!=8:
            raise ValueError('Incomplete set of phase views')
        views=torch.stack([descriptor(x,y) for x,y in zip(time,pa)],0)
        values=views.mean(0) if reducer is None else reducer(views)
        time.clear()
        pa.clear()
        return dict(phase_orbit.ensemble_moments(phases),correlations=to_numpy(values,np.float32))
    net=reader.core.id_backbone
    a=net.t1.register_forward_hook(lambda module,args,out:time.append(out))
    b=net.pa_b2.register_forward_hook(lambda module,args,out:pa.append(out))
    try:
        f,logits=phase_orbit.extract(reader,iq,device,None,batch,aggregate=aggregate,
                                    return_phase_logits=True,phase_eighths=True,fast_transfer=True)
    finally:
        a.remove()
        b.remove()
    extra=f.pop('correlations')
    if extra.shape!=(len(iq),width) or not np.isfinite(extra).all():
        raise ValueError('Unusable time/PA correlation blocks')
    return dict(f,teacher_phase_logits=logits),extra


def extract(raw,restored,encoder):
    blocks=[]
    def collect(iq,recovered):
        mapped,native,z=encoder(iq,recovered)
        blocks.append(z)
        return mapped,native
    core=spectral.extract(raw,restored,collect)
    extra=np.pad(np.column_stack(blocks),((0,0),(0,(DEPTH-spectral.DEPTH)*320-2*WIDTH)))
    return np.concatenate((core,extra.reshape(len(raw),-1,320)),axis=1).astype('f')


def unfold(x):
    flat=x[...,spectral.DEPTH:,:].reshape(*x.shape[:-2],-1)[...,:2*WIDTH]
    return flat.reshape(*x.shape[:-2],2,WIDTH)


def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)


def similarities(q,centers):
    """Center on the currently registered templates, independently for both paths."""
    sims=[]
    start=0
    for width in BLOCKS:
        stop=start+width
        c=centers[:,:,start:stop]
        mean=c.mean(0)
        x=unit(q[:,:,start:stop]-mean)
        ref=unit(c-mean)
        sims.append(sum(x[:,p]@ref[:,p].T for p in (0,1))/2.)
        start=stop
    return np.stack(sims,axis=1)


def margins(h,witness):
    if witness.shape!=(len(h),3,h.shape[1]) or not np.isfinite(witness).all():
        raise ValueError('Wrong independent witnesses')
    j=h.argmax(1)
    s=witness[np.arange(len(j)),:,j]
    other=witness.copy()
    other[np.arange(len(j)),:,j]=-np.inf
    v=(s-other.max(2))/np.maximum(witness.std(2),1e-12)
    # Zero is acceptance for the main decision. An exact tie is not corroboration.
    return np.where(v==0.,-1e-12,v)


def step(h,previous,start,cut,profile,shift,limits,wait,witness):
    """Reproduce the two joint histories and check only conditional recovery."""
    g=transition.pool(h)-cut[1,0]
    z=review.corroboration(h,profile,shift)
    retain=z-limits[0]
    if not start:
        return np.repeat(np.minimum(g,retain)[:,None],5,axis=1)
    tests,win,_=admission.values(h,h,start)
    entry=win if cut[2,5] else np.minimum(win,tests[:,1]-cut[2,1])
    legacy=np.minimum(-win,z-limits[1])
    recovery=np.minimum(-win,z-wait[0])
    confirmed=np.minimum(recovery[:,None],margins(h,witness))
    rescue=np.column_stack((legacy,recovery,np.maximum(legacy[:,None],confirmed)))
    stay=np.minimum(previous,retain[:,None])
    return np.minimum(g[:,None],np.maximum(np.maximum(stay,entry[:,None]),rescue))


class Correlation(prior.Conditional):
    version,depth=VERSION,DEPTH

    @classmethod
    def register(cls,batch,previous=None,params=None):
        if batch.ndim!=4 or batch.shape[1:]!=(5,cls.depth,320) or not np.isfinite(batch).all():
            raise ValueError('Need five paired observations per device')
        prev=None
        if previous is not None:
            if not isinstance(previous,cls):
                raise ValueError('Wrong registration space')
            prev=prior.Conditional(previous.x[:,:,:spectral.DEPTH].copy(),previous.counts,
                                   previous.cuts,previous.audit,previous.params)
        core=prior.Conditional.register(batch[:,:,:spectral.DEPTH].copy(),prev,params)
        x=batch.copy() if previous is None else np.concatenate((previous.x,batch))
        return cls(x,core.counts,core.cuts,core.audit,core.params)

    @cached_property
    def comparison(self):
        return w.Comparison(self.x[:,:,:spectral.DEPTH].copy(),self.params['table'])

    @cached_property
    def centers(self):
        return unfold(self.x).mean(1,dtype=float)

    def trace(self,q):
        quartet,center=self.comparison(q[:,:spectral.DEPTH].copy())
        responses=unfold(q).astype(float)
        stages=((center[:,:n]+self.params[f'shift_{n}'][1],
                 similarities(responses,self.centers[:n])) for n in self.counts)
        return self.replay(quartet,stages)

    def replay(self,quartet,stages):
        a=transition.pool(quartet)-self.cuts[-1,0,1,0]
        b=admission.history(quartet,quartet,self.counts,self.cuts[:,0])[:,1]
        prev=None
        start=0
        for i,(n,(h,witness)) in enumerate(zip(self.counts,stages,strict=True)):
            shift=self.params[f'shift_{n}'][1]
            cut=self.cuts[i,3]
            prev=step(h,prev,start,cut,self.params[f'ref_{n}'],shift,
                      self.params[f'limits_{n}'],self.params[f'wait_{n}'],witness)
            start=n
        global_margin=transition.pool(h)-cut[1,0]
        return np.column_stack((a,b,global_margin,prev)),np.column_stack((quartet,h,h,h)),witness

    def scores(self,q):
        return self.trace(q)[:2]


class Membership(prior.Membership):
    version,space,depth,arms,primary,backend=VERSION,SPACE,DEPTH,ARMS,PRIMARY,Correlation

    def identity_scores(self,h,arm):
        return h.reshape(4,-1)[ARMS.index(arm)//2]
