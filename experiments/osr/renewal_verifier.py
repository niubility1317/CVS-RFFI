"""Recompute both paths for every claim. The verifier never proposes or changes an identity."""
import numpy as np
from scipy.special import logsumexp
from experiments.pamf_phase2_practical.io import require
from . import anchor_verifier as base, nomination_verifier as sel

SPACE="osr-gallery-renewal-v1"
MODES=("uniform","direct","identity_lr")
TERMS=("pooled","nominee","alternative","equal","exchangeable","no_kernel","no_front",
       "no_rest","with_self","best_other","mean_other","max_paths","bounded",
       "legacy","claim","member")
POLICIES=("live","floor","renew")
CONTROLS=("birth_uniform","always_uniform","old_uniform")
RULES=CONTROLS+tuple(action+"_"+name for action in POLICIES for name in TERMS)
ARMS=base.REFERENCE+MODES+RULES
PRIMARY="renew_pooled"


def calibrate(K,old):
    """Estimate genuine vs random impostor and nomination frequency on enrollment folds."""
    folds=[(z,None,c,keep,i) for z,_,c,keep,i in base.support_folds(K,old)]
    obs=sel.collect(folds)
    control,stats=sel.fit_directions(*obs)
    true,_,_,foreign=obs
    gap,cov,mid=sel.pair(sel.population(true),sel.population(foreign))
    w=sel.direction(cov,gap)
    n=K.shape[-1]//5
    support=[]
    for z,_,_,keep,_ in folds:
        wins=z[keep]==z[keep].max(-1,keepdims=True)
        votes=(wins/wins.sum(-1,keepdims=True)).mean(1)
        support.append(np.diag(votes))
    freq=float(np.mean(support))
    rate=(n*freq+1./(n-1))/(n+1.)
    cut=np.empty((9,3))
    cut[:8,:2]=control[:,[sel.MODES.index(k) for k in MODES[:2]]]
    cut[:8,2]=np.r_[w@mid,1.,w]
    cut[8]=[rate,1.-rate,1./n]
    require(np.isfinite(cut).all() and 0.<rate<1.,"Invalid registration statistics")
    return cut,dict(trials=stats["trials"],prior=rate,vote=freq,separation=float(w@gap))


def terms(claim,rescue,values,rate):
    """Log evidence for the nominated identity and the mixture of other identities."""
    n=claim.shape[1]
    require(n>1 and rescue.shape==claim.shape and values.shape==(*claim.shape,len(MODES))
            and 0.<rate<1.,"Bad renewal evidence")
    own=values[:,:,2]
    others=np.where(np.eye(n,dtype=bool),-np.inf,own[:,None,:])
    def mix(a,b,p=rate):
        return np.logaddexp(a+np.log(p),b+np.log1p(-p))
    rest=logsumexp(others,axis=-1)-np.log(n-1.)
    best=others.max(-1)
    avg=(own.sum(-1,keepdims=True)-own)/(n-1.)
    pooled=logsumexp(own,axis=1,keepdims=True)-np.log(n)
    a=claim+.5*own
    b=.5*(rescue+rest)
    member=np.tanh(.5*rescue)
    out=np.stack((mix(a,b),a,b,mix(a,b,.5),mix(a,b,1./n),
                  mix(claim,.5*rescue),mix(own,rest),mix(a,.5*rescue),
                  mix(a,.5*(rescue+pooled)),mix(a,.5*(rescue+best)),mix(a,.5*(rescue+avg)),
                  np.maximum(a,b),mix(claim+np.tanh(.5*own),member+np.tanh(.5*rest)),
                  np.maximum(claim,member),claim,member),axis=-1)
    require(np.isfinite(out).all(),"Nonfinite renewal scores")
    return out


def blend(mode,last,now,old,n):
    if mode=="renew":
        return (old*last+(n-old)*now)/n
    if mode=="floor":
        return np.minimum(last,now)
    require(mode=="live","Unknown update")
    return now


def update(history,controls,values,*,modes,cut):
    old=0 if history is None else history.shape[1]
    n=values.shape[1]
    require(modes==MODES and controls.shape==(*values.shape[:2],len(base.REFERENCE))
            and np.isfinite(controls).all() and (not old or
            (history.shape==(len(values),old,len(ARMS)) and old<n)),"Wrong renewal prefix")
    claim=controls[:,:,base.REFERENCE.index("tangent_link")]
    rescue=controls[:,:,base.REFERENCE.index("clipped")]
    matched=base.policies(old,claim,rescue,values[:,:,:1])
    if old:
        matched[:,:old]=np.minimum(matched[:,:old],history[:,:old,[ARMS.index(k) for k in CONTROLS]])
    current=terms(claim,rescue,values,cut[-1,0])
    result=[controls,values,matched]
    for policy in POLICIES:
        x=current.copy()
        if old:
            cols=[ARMS.index(policy+"_"+name) for name in TERMS]
            x[:,:old]=blend(policy,history[:,:old,cols],current[:,:old],old,n)
        result.append(x)
    return np.concatenate(result,axis=-1)


class Bank(base.Bank):
    version=SPACE
    use_precision=False
    shape=(9,3)
    rules=RULES
    fit=staticmethod(calibrate)
    update_gallery=staticmethod(update)

    @staticmethod
    def evidence(z,p,old,cut):
        return sel.Bank.evidence(z,p,old,cut[:8])

    def verify(self,name,frames,*,space,arm=PRIMARY):
        if arm==base.BASELINE:
            return base.baseline(self.names,self.sizes,name,frames,registered_space=self.space,space=space)
        require(space and space==self.space and name in self.names and arm in RULES,"Wrong identity or rule")
        j=self.names.index(name)
        previous=0
        score=None
        for n,cut,frame in zip(self.sizes,self.cuts,frames,strict=True):
            if j<n:
                z,claim,rescue=frame
                require(z.shape==(6,n) and claim.shape==rescue.shape==(n,),"Invalid renewal frame")
                v=self.evidence(z[None],None,previous,cut)
                if arm in CONTROLS:
                    mode="floor"
                    current=base.policies(previous,claim[None],rescue[None],v[:,:,:1])[0,j,CONTROLS.index(arm)]
                else:
                    mode,key=arm.split("_",1)
                    current=terms(claim[None],rescue[None],v,cut[-1,0])[0,j,TERMS.index(key)]
                score=current if score is None else blend(mode,score,current,previous,n)
            previous=n
        require(score is not None and np.isfinite(score),"No finite renewal score")
        return dict(candidate=name,margin=float(score),accepted=bool(score>=0),output=name if score>=0 else None)
