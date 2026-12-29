"""Condition a new-name penalty on separately scored alternatives from disjoint views."""
import numpy as np
from experiments.pamf_phase2_practical.io import require
from . import anchor_verifier as base,nomination_verifier as nomination

SPACE="osr-alternative-v1"
CHECKS=("split","reverse","same","residual","runner","common","peak")
GATES=("guard","reverse_guard","same_guard","residual_guard","runner_guard","common_guard","peak_guard")
MODES=("uniform","direct")+CHECKS+GATES+("constant","positive","opposite")
RULES=tuple(action+"_"+key for action in base.POLICIES for key in MODES)
ARMS=base.REFERENCE+MODES+RULES
PRIMARY="birth_guard"


def groups(z):
    """Keep both responses of each feature family together."""
    require(z.ndim==3 and z.shape[1]==6 and z.shape[2]>1 and np.isfinite(z).all(),"Invalid response fields")
    s=z.reshape(len(z),3,2,-1).mean(2)
    return s,(s.sum(1,keepdims=True)-s)/2.


def choose(x):
    """For every claimed j, pick the leading k != j; divide mass across exact ties."""
    n=x.shape[-1]
    eligible=np.where(np.eye(n,dtype=bool),-np.inf,x[...,None,:])
    top=eligible==eligible.max(axis=-1,keepdims=True)
    return top/top.sum(axis=-1,keepdims=True)


def alternative(z,beta):
    s,v=groups(z)
    a,b=choose(s),choose(v)
    def apply(w,t):
        return np.einsum("bvjk,bvk->bvj",w,t).mean(1)
    cross=apply(a,v)
    rev=apply(b,s)
    same=apply(a,s)
    residual=apply(a,v-s*beta[None,:,None])
    mean=z.mean(1)
    runner=np.einsum("bjk,bk->bj",choose(mean),mean)
    common=(mean.sum(1,keepdims=True)-mean)/(mean.shape[1]-1)
    peak=np.broadcast_to(mean.max(1,keepdims=True),mean.shape)
    return np.stack((cross,rev,same,residual,runner,common,peak),axis=-1)


def moments(x,w):
    require(w.sum()>0,"No eligible simulated trials")
    w=w/w.sum()
    mean=w@x
    return mean,w@((x-mean)**2)


def misnamed_trials(folds,beta,*,measure=None):
    pos,neg=[],[]
    for z,plan,_,keep,absent in folds:
        val=alternative(z,beta) if measure is None else measure(z,plan)
        mean=z.mean(1)
        top=mean==mean.max(1,keepdims=True)
        vote=top/top.sum(1,keepdims=True)
        wrong=vote[keep]*(1.-np.eye(keep.sum()))
        # Condition known examples on a wrong proxy claim. No true name enters any input.
        ix=np.nonzero(wrong)
        pos.append((val[keep][ix],wrong[ix]))
        ix=vote[absent]>0
        neg.append((val[absent,ix],vote[absent,ix]))
    def join(records):
        return tuple(np.concatenate(g) for g in zip(*records,strict=True))
    return join(pos),join(neg)


def calibrate(K,old):
    # Retain the compact responses, not the per-fold kernel models.
    folds=[(z,None,c,keep,i) for z,_,c,keep,i in base.support_folds(K,old)]
    true,weight,hard,foreign=nomination.collect(folds)
    controls,info=nomination.fit_directions(true,weight,hard,foreign)
    screen=foreign.reshape(-1,3,2).mean(2)
    check=(screen.sum(1,keepdims=True)-screen)/2.
    x=screen-screen.mean(0)
    y=check-check.mean(0)
    beta=(x*y).sum(0)/np.maximum((x*x).sum(0),1.e-10)
    pos,neg=misnamed_trials(folds,beta)
    a,va=moments(*pos)
    b,vb=moments(*neg)
    scale=np.sqrt(.5*(va+vb)+1.e-10)
    # Identical standardized direction on both frontends. Sign is never selected by query results.
    cut=np.zeros((8,2+len(CHECKS)))
    cut[:,:2]=controls[:,[nomination.MODES.index(k) for k in ("uniform","direct")]]
    cut[0,2:]=(a+b)*.5
    cut[1,2:]=scale
    cut[2:5,2]=beta
    return cut,dict(true_top=info["genuine_top"],trials=info["trials"],beta=beta.tolist(),
                    mass=[float(pos[1].sum()),float(neg[1].sum())],gap=((a-b)/scale).tolist())


def protect(u,evidence):
    """Only relax a negative increment toward zero, leaving all positive increments unchanged."""
    return u+np.maximum(-u,0.)*np.tanh(.5*np.maximum(evidence,0.))


class Bank(base.Bank):
    version=SPACE
    use_precision=False
    shape=(8,2+len(CHECKS))
    rules=RULES
    fit=staticmethod(calibrate)

    @staticmethod
    def evidence(z,p,old,cut):
        a=nomination.Bank.evidence(z,p,old,cut[:,:2])
        e=(alternative(z,cut[2:5,2])-cut[0,2:])/cut[1,2:]
        u=a[:,:,:1]
        controls=(np.maximum(u,u/2.),np.maximum(0.,u),protect(u,-e[:,:,:1]))
        return np.concatenate((a,e,protect(u,e),*controls),axis=-1)

    def verify(self,name,frames,*,space,arm=PRIMARY):
        return super().verify(name,frames,space=space,arm=arm)
