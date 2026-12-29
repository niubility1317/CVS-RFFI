"""Compare alternative identities on two equal-size enrollments of the same support probe."""
import sys

import numpy as np
from scipy.special import logsumexp
from experiments.pamf_phase2_practical.io import require
from . import aligned_conditional as prev,aligned_readout as local
from .aligned_bivariate import episode_indices
from .aligned_conditional import SHAPE,paired,parent,base

SPACE=prev.SPACE+"-alternate-v1"
BASE=("plane_margin","locked_plane","contrast","conditional","contrast_link","conditional_link",
      "locked_contrast","locked_conditional","raw_local","restored_local","joint_name")
MODES=("uniform","confirmed","displaced","excess","joint","raw_select","restored_select",
       "latent","peak","reverse")
ARMS=BASE+MODES+tuple(a+"_rescue" for a in MODES)+tuple("locked_"+a for a in MODES)+("current_confirmed",)
PRIMARY="locked_confirmed"
CONFIRM=MODES.index("confirmed")
SIZE=4+6+2*len(MODES)


def omit(x):
    """Row j contains all names except j, in the same order in each modality."""
    n=x.shape[-1]
    idx=np.broadcast_to(np.arange(n),(n,n))[~np.eye(n,dtype=bool)].reshape(n,n-1)
    return x[...,idx]


def sum_other(x):
    """Log sums over all but one element, including for nearly point-mass weights."""
    prefix=np.logaddexp.accumulate(x,axis=-1)
    suffix=np.logaddexp.accumulate(x[...,::-1],axis=-1)[...,::-1]
    out=np.empty_like(prefix)
    out[...,0]=suffix[...,1]
    out[...,-1]=prefix[...,-2]
    out[...,1:-1]=np.logaddexp(prefix[...,:-2],suffix[...,2:])
    return out


def alternate(x):
    t,a,b=(omit(x[...,j]) for j in range(3))
    u=(a+b)*.5
    m=t.shape[-1]
    total=lambda z:logsumexp(z,axis=-1)
    joint=total(t+u)
    uniform=total(t)-np.log(m)
    confirmed=joint-total(u)
    displaced=total(u+sum_other(t))-total(u)-np.log(m-1)
    return np.stack((uniform,confirmed,displaced,confirmed-uniform,joint-np.log(m),
                     total(t+a)-total(a),total(t+b)-total(b),total(u)-np.log(m),
                     t.max(-1),joint-total(t)),axis=-1)


def conditional_episode(K,y,n,h,f):
    tr,te=episode_indices(n,h,f)
    fit=prev.Regressors(K[np.ix_(tr,tr)],y[tr],4)
    old,costs=fit.score(K[np.ix_(te,tr)],y[te])
    return tr,te,old,costs


def episode(K,y,grams,n,h,f):
    tr,te,old,_=conditional_episode(K,y,n,h,f)
    values=[old[:,:,prev.MODES.index("conditional")]]
    for g in grams:
        m=local.Readout(g[:,tr][:,:,tr],4)
        vote,s=m.apply(g[:,te][:,:,tr],g.diagonal(axis1=1,axis2=2)[:,te])
        values.append(s[:,:,2])
        if len(values)==2:
            nomination=vote
    return np.stack(values,axis=-1),nomination


def temperatures(x):
    # x[removed,position,probe,name,channel]. The removed probe is last.
    i=np.arange(x.shape[0]-1)
    pos=x[:,:,i,i].reshape(-1,3)
    neg=x[:,:,-1].reshape(-1,3)
    mu=(pos.mean(0)+neg.mean(0))*.5
    beta=np.maximum(pos.mean(0)-neg.mean(0),0.)/(.5*(pos.var(0)+neg.var(0))+1.e-10)
    return np.stack((mu,beta))


def matching(n):
    """U removes h, M removes g instead. Probe h and competing name j stay fixed."""
    ids=np.arange(n)
    h,g,j=np.nonzero((ids[:,None,None]!=ids[None,:,None])&
                     (ids[:,None,None]!=ids[None,None,:])&
                     (ids[None,:,None]!=ids[None,None,:]))
    # Probe h is last in U and in sorted order (without g) in M.
    return (h,slice(None),-1,j-(j>h)),(g,slice(None),h-(h>g),j-(j>g))


def paired_trials(scores,proposals):
    n=len(scores)
    u,m=matching(n)
    p=(n*proposals+1./(n-1))/(n+1)
    w=(p[u]*p[m]).reshape(n,(n-1)*(n-2),5)
    w/=w.sum(1,keepdims=True)
    return scores[u].reshape(-1,scores.shape[-1]),scores[m].reshape(-1,scores.shape[-1]),w.ravel()/(n*5)


def quantile(x,w):
    order=np.argsort(x)
    return x[order[np.searchsorted(w[order].cumsum(),.9)]]


def calibrate(K,fields,features):
    n=len(fields)
    rule,_=prev.calibrate(K,fields)
    control=rule[:,[prev.MODES.index(k) for k in ("contrast","conditional")]]
    y=prev.witness(fields.reshape(-1,*SHAPE))
    grams=[]
    for offset in (0,21):
        a=local.channels(features,offset)
        grams.append(local.gram(a,a))
    probes,votes=zip(*(episode(K,y,grams,n,h,f) for h in range(n) for f in range(5)))
    x=np.stack(probes).reshape(n,5,n,n-1,3)
    p=np.stack(votes).reshape(n,5,n,n-1)
    mu,beta=temperatures(x)
    scores=np.stack([alternate((a-mu)*beta) for a in x])
    absent,present,w=paired_trials(scores,p)
    cut=np.array([quantile(s,w) for s in absent.T])
    scale=np.sqrt(w@((absent-w@absent)**2)+1.e-10)
    stats=dict(slopes=beta.tolist(),paired_trials=len(w),support_false=(w@(absent>=cut)).tolist(),
               support_recovery=(w@(present>=cut)).tolist(),mean_shift=(w@(present-absent)).tolist(),
               paired_win=(w@((present>absent)+.5*(present==absent))).tolist())
    return np.r_[control.ravel(),mu,beta,cut,scale],stats


class Model(prev.Model):
    modes=MODES

    def __init__(self,bank,fields,rule):
        require(rule.shape==(SIZE,) and np.isfinite(rule).all() and (rule[2:4]>0).all()
                and (rule[7:10]>=0).all() and (rule[-len(MODES):]>0).all(),"Invalid alternate rule")
        self.rule=rule
        self.cut,self.scale=rule[:4].reshape(2,-1)
        self.mu,self.beta=rule[4:10].reshape(2,-1)
        self.limits,self.spread=rule[10:].reshape(2,-1)
        self.gate=bank.gate
        self.fit=prev.Regressors(self.gate.gram.mean(0),prev.witness(fields.reshape(-1,*SHAPE)),5)
        self.components=[]
        for offset in (0,21):
            a=local.channels(self.gate.bank,offset)
            self.components.append((offset,a,local.Readout(local.gram(a,a),5)))

    def margins(self,x,z):
        scores,_=self.fit.score(*self.inputs(x,z))
        old=scores[:,:,[prev.MODES.index(k) for k in ("contrast","conditional")]]
        values=[old[:,:,1]]
        for offset,bank,model in self.components:
            a=local.channels(x,offset)
            _,raw=model.apply(local.gram(a,bank),(a*a).sum(2))
            values.append(raw[:,:,2])
        evidence=(np.stack(values,axis=-1)-self.mu)*self.beta
        alt=(alternate(evidence)-self.limits)/self.spread
        joint=evidence[:,:,0]+evidence[:,:,1:].mean(2)
        return np.concatenate(((old-self.cut)/self.scale,
                  np.stack((values[1],values[2],joint),axis=2),alt),axis=2)

    def deployed(self,x,z,j):
        values=self.margins(x[None],z[None])[0,j]
        return values[1],values[5+CONFIRM]


def combine(plane,z):
    linked=plane[...,None]+np.tanh(.5*z[...,:2])
    rescue=np.maximum(linked[...,1:2],np.tanh(.5*z[...,5:]))
    return linked,rescue


def update(previous,plane,z):
    require(z.shape==(*plane.shape,5+len(MODES)) and np.isfinite(z).all()
            and np.isfinite(plane).all(),"Invalid alternative evidence")
    linked,rescue=combine(plane,z)
    current=np.concatenate((plane[...,None],linked,rescue),axis=2)
    locked=current.copy()
    if previous is not None:
        n=previous.shape[1]
        require(previous.shape==(len(z),n,len(ARMS)) and n<plane.shape[1],"Wrong prefix")
        cols=[ARMS.index("locked_"+k) for k in ("plane","contrast","conditional",*MODES)]
        locked[:,:n]=np.minimum(locked[:,:n],previous[:,:,cols])
    fresh=np.maximum(locked[:,:,2],np.tanh(.5*z[:,:,5+CONFIRM]))
    return np.concatenate((current[:,:,:1],locked[:,:,:1],z[:,:,:2],linked,locked[:,:,1:3],
                           z[:,:,2:],rescue,locked[:,:,3:],fresh[...,None]),axis=2)


class Bank(prev.Bank):
    verifier="aligned_alternate"
    space=SPACE
    arms=ARMS
    model_type=Model
    combine=staticmethod(update)

    def fit_rule(self,bank,fields):
        return calibrate(bank.gate.gram.mean(0),fields,bank.gate.bank)

    def make_model(self,bank,fields,rule):
        return Model(bank,fields,rule)

    def verify_claim(self,feature,fields,name,*,space):
        require(space==parent.SPACE and feature.shape==(parent.DEPTH,320)
                and fields.shape==SHAPE and np.isfinite(fields).all(),"Expected one aligned descriptor")
        j=self.names.index(name)
        margins=[]
        for bank,model in self.stages:
            if j>=len(bank.names):
                continue
            s,_,_,z=bank.gate.full(feature[None])
            plane=bank.table(s,z)[0,j,2]
            r,a=model.deployed(feature,fields,j)
            margins.append(float(max(plane+np.tanh(.5*r),np.tanh(.5*a))))
        require(np.isfinite(margins).all(),"Nonfinite decision")
        score=min(margins)
        return dict(candidate=name,margin=score,accepted=score>=0,output=name if score>=0 else None)


if __name__=="__main__":
    base.run(*sys.argv[1:],bank_type=Bank)
