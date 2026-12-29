"""Separate signed cohort terms from total and leave-claim-out projection energy."""
import numpy as np
from experiments.pamf_phase2_practical.io import require
from . import anchor_verifier as base,nomination_verifier as nomination,alternative_verifier as previous

SPACE="osr-complement-v1"
CHECKS=("common","opponent","level","geometry","saturation","span","whole","diagonal","trim","split")
GATES=tuple(k+"_guard" for k in CHECKS[:-1])+("guard",)
MODES=("uniform","direct")+CHECKS+GATES+("constant","positive")
RULES=tuple(action+"_"+key for action in base.POLICIES for key in MODES)
ARMS=base.REFERENCE+MODES+RULES
PRIMARY="birth_span_guard"


def geometry(models):
    """Store D P^{-1} D and the normalized square-root precision vector."""
    d=np.stack([np.sqrt(m.solve.diagonal()) for m in models])
    normal=np.stack([m.normal for m in models])
    scaled=d[:,:,None]*normal*d[:,None,:]
    return np.concatenate((scaled,(d/d.mean(1,keepdims=True))[:,None,:]),axis=1)


def decompose(z,plan):
    n=z.shape[-1]
    require(plan.shape==(6,n+1,n) and z.shape[1:]==(6,n) and (abs(z)<1.).all(),
            "Invalid partial correlation field")
    u=z/np.sqrt(1.-z*z)
    scale=plan[:,-1,:]
    # The centered-ridge normal has 1 as an eigenvector, and its RHS sums to zero.
    balance=(u*scale).sum(-1)
    q=np.einsum("qvi,vij,qvj->qv",u,plan[:,:-1,:],u)
    total=np.log1p(np.maximum(0.,q))
    part=np.log1p(u*u)
    energy=total[:,:,None]-part
    return u,balance,total,energy


def measure(z,plan):
    n=z.shape[-1]
    u,_,total,energy=decompose(z,plan)
    scale=plan[:,-1,:]
    direct=z.mean(1)
    def repeat(a):
        return np.broadcast_to(a.mean(1)[:,None],direct.shape)
    level=repeat(z.sum(-1))/(n-1)
    shape=repeat(((1.-scale)*u).sum(-1))/(n-1)
    link=repeat((z-u).sum(-1))/(n-1)
    opposite=-direct/(n-1)
    diagonal=np.log1p(np.maximum((u*u).sum(-1,keepdims=True)-u*u,0.)).mean(1)
    s,v=previous.groups(z)
    split=np.einsum("bvjk,bvk->bvj",previous.choose(s),v).mean(1)
    return np.stack((level+opposite,opposite,level,shape,link,energy.mean(1),
                     repeat(total),diagonal,repeat(energy.min(-1)),split),axis=-1)


def calibrate(K,old):
    folds=[(z,geometry(models),c,keep,i) for z,models,c,keep,i in base.support_folds(K,old)]
    controls,info=nomination.fit_directions(*nomination.collect(folds))
    pos,neg=previous.misnamed_trials(folds,None,measure=measure)
    a,va=previous.moments(*pos)
    b,vb=previous.moments(*neg)
    scale=np.sqrt(.5*(va+vb)+1.e-10)
    cut=np.zeros((8,2+len(CHECKS)))
    cut[:,:2]=controls[:,[nomination.MODES.index(k) for k in ("uniform","direct")]]
    cut[0,2:]=(a+b)*.5
    cut[1,2:]=scale
    balance=0.
    lower=np.inf
    for z,plan,_,_,_ in folds:
        _,check,_,energy=decompose(z,plan)
        balance=max(balance,float(abs(check).max()))
        lower=min(lower,float(energy.min()))
    return cut,dict(true_top=info["genuine_top"],trials=info["trials"],
                    mass=[float(pos[1].sum()),float(neg[1].sum())],gap=((a-b)/scale).tolist(),
                    balance=balance,minimum_log_ratio=lower)


class Bank(base.Bank):
    version=SPACE
    shape=(8,2+len(CHECKS))
    geometry=staticmethod(geometry)
    rules=RULES
    fit=staticmethod(calibrate)

    @staticmethod
    def geometry_shape(n):
        return 6,n+1,n

    @staticmethod
    def evidence(z,p,old,cut):
        a=nomination.Bank.evidence(z,p,old,cut[:,:2])
        e=(measure(z,p)-cut[0,2:])/cut[1,2:]
        u=a[:,:,:1]
        return np.concatenate((a,e,previous.protect(u,e),np.maximum(u,u/2.),np.maximum(0.,u)),axis=-1)

    def verify(self,name,frames,*,space,arm=PRIMARY):
        return super().verify(name,frames,space=space,arm=arm)
