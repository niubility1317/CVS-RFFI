"""Isolate the rivalry-induced mean shift and within-group covariance in six-view verification."""
import numpy as np
from experiments.pamf_phase2_practical.io import require
from . import anchor_verifier as base

SPACE="osr-nomination-v1"
MODES=("direct","winner","uniform","change_mean","change_cov","matched",
       "diag_winner","diag_uniform","diag_matched","native_uniform","winning_lr",
       "winner_contrast","uniform_contrast","matched_contrast")
RULES=tuple(action+"_"+key for action in base.POLICIES for key in MODES)
ARMS=base.REFERENCE+MODES+RULES
PRIMARY="birth_uniform"


def observations(K,old):
    return collect(base.support_folds(K,old))


def collect(folds):
    true,weight,winning,uniform=[],[],[],[]
    for z,_,_,keep,absent in folds:
        r=z.transpose(0,2,1)
        mean=r.mean(2)
        top=mean==mean.max(1,keepdims=True)
        votes=top/top.sum(1,keepdims=True)
        j=np.arange(len(r)-1)
        true.append(r[keep,j])
        weight.append(votes[keep,j])
        winning.append(votes[absent]@r[absent])
        uniform.append(r[absent])
    return np.concatenate(true),np.concatenate(weight),np.stack(winning),np.concatenate(uniform)


def population(x,weights=None):
    if weights is None:
        weights=np.ones(len(x))
    require(x.shape==(len(weights),6) and (weights>=0).all() and weights.sum()>0,"Empty trial population")
    w=weights/weights.sum()
    mu=w@x
    y=x-mu
    return mu,(y.T*w)@y


def pair(p,q):
    return p[0]-q[0],.5*(p[1]+q[1]),.5*(p[0]+q[0])


def direction(cov,gap):
    return np.linalg.pinv(cov,hermitian=True,rcond=1.e-10)@gap


def fit_directions(truth,vote,hard,foreign):
    pos=population(truth)
    neg=population(hard)
    h=pair(pos,neg)
    u=pair(pos,population(foreign))
    s=pair(population(truth,vote),neg)
    d=np.ones(6)/6.
    def axis(t):
        return direction(t[1],t[0])
    def diagonal(t):
        return t[0]/np.maximum(np.diag(t[1]),1.e-10)
    axes=[d,axis(h),axis(u),direction(h[1],u[0]),direction(u[1],h[0]),axis(s),
          diagonal(h),diagonal(u),diagonal(s)]
    # Use a common genuine vs hardest-outlier midpoint and spread for every direction.
    def normal(w,t):
        return (t[2]@w,np.sqrt(w@t[1]@w+1.e-10),*w)
    def lr(w,t):
        return (t[2]@w,1.,*w)
    result=[normal(w,h) for w in axes]+[normal(axis(u),u),lr(axis(h),h)]
    # Discriminant contribution conditional on the global mean match.
    for t in (h,u,s):
        w=axis(t)-d*((d@t[0])/max(d@t[1]@d,1.e-10))
        result.append(lr(w,t))
    coeff=np.asarray(result).T
    require(coeff.shape==(8,len(MODES)) and np.isfinite(coeff).all(),"Invalid six-field rule")
    def agreement(w):
        return float(w.sum()/max(np.linalg.norm(w)*np.sqrt(6.),1.e-10))
    return coeff,dict(genuine_top=float(vote.mean()),trials=[len(truth),len(hard),len(foreign)],
                      difference=[float(t[0]@d) for t in (h,u,s)],
                      alignment=[agreement(w) for w in axes],
                      coefficients=np.stack(axes).tolist())


def calibrate(K,old):
    return fit_directions(*observations(K,old))


class Bank(base.Bank):
    version=SPACE
    use_precision=False
    shape=(8,len(MODES))
    rules=RULES
    fit=staticmethod(calibrate)

    @staticmethod
    def evidence(z,p,old,cut):
        require(z.ndim==3 and z.shape[1]==6 and np.isfinite(z).all(),"Invalid similarity")
        return (z.transpose(0,2,1)@cut[2:]-cut[0])/cut[1]

    def verify(self,name,frames,*,space,arm=PRIMARY):
        return super().verify(name,frames,space=space,arm=arm)
