"""Estimate the covariance among nonmatching names, masking the probe's own column."""
import numpy as np
from scipy.special import logsumexp
from experiments.pamf_phase2_practical.io import require
from . import set_logistic_verifier as trial,projected_roster_verifier as direction
from . import joint_history_verifier as history
from .association_verifier import WIDTH,AUX,INPUT,encode,measure,combine
from .frozen_registration import RegisteredBank

VERSION="osr-impostor-precision-c8-v1"
METHODS=("conditional","paired","guarded","diagonal","offset","offset_diag","binary","base",
         "named","current","veto","admit","raw","raw_diagonal","raw_offset","raw_binary")
PRIMARY="conditional"


def impostor(z,y):
    # A device cannot supply impostor values for itself. Mean-fill the single missing column.
    mask=np.arange(z.shape[1])[None,:]!=y[:,None]
    counts=mask.sum(0)
    require(np.all(counts>1) and np.all(counts==counts[0]),"Need equal support counts")
    mu=np.where(mask,z,0.).sum(0)/counts
    r=np.where(mask,z-mu,0.)
    covariance=r.T@r/(counts[0]-1.)
    return mu,covariance


def precision(cov):
    n=len(cov)
    scale=np.sqrt(np.diag(cov).clip(1.e-10))
    corr=cov/scale[:,None]/scale[None]
    lam=n/(2.*n-2.)
    Q=(1.-lam)*corr+lam*np.eye(n)
    inv=np.linalg.solve(Q,np.eye(n))/scale[:,None]/scale[None]
    diagonal=np.diag(1./scale**2)
    # Eliminate a common positive or negative shift without using another query.
    def remove(A):
        b=A.sum(1)
        return A-np.outer(b,b)/b.sum()
    return np.stack((inv,diagonal,remove(inv),remove(diagonal))),lam


def coordinates(z,mu,P):
    raw=np.einsum("bi,kij->bjk",z-mu,P,optimize=True)
    return raw/np.sqrt(P.diagonal(axis1=1,axis2=2).T.clip(1.e-14))


def fit(z,y):
    mu,cov=impostor(z,y)
    P,lam=precision(cov)
    v=coordinates(z,mu,P)
    good=v[np.arange(len(y)),y]
    shift=good.mean(0).clip(0.)
    axis=np.sqrt(cov.diagonal().clip(1.e-10))
    corr=cov/axis[:,None]/axis[None]
    stats=dict(shift=shift.tolist(),shrinkage=lam,mean=float(mu.mean()),
               range=float(np.ptp(mu)),rms=float(np.mean(corr[np.triu_indices(len(mu),1)]**2)**.5),
               condition=float(np.linalg.cond(P[0])))
    return (mu,P,shift),stats


def predict(z,head):
    mu,P,shift=head
    ll=shift*(coordinates(z,mu,P)-.5*shift)
    return logsumexp(ll,axis=1)-np.log(z.shape[1]),ll


def evaluate(model,x,e):
    n,reference,head,a,b=model
    z=direction.logits(trial.comparisons(reference,x,e),head)
    full,nominee=predict(z[:,:,1],a)
    binary,_=predict(z[:,:,0],b)
    base=logsumexp(z[:,:,1],axis=1)-np.log(n)
    return np.column_stack((full,binary[:,0],base)),nominee[:,:,0]


def calibrate(values,error):
    (base,states),stats=trial.calibrate(values,error)
    heads,logs=[],[]
    for n,ref,head in states:
        holds=None
        if heads:
            start=heads[-1][0]
            test,_=evaluate(heads[-1],values[start:n].reshape(-1,WIDTH),error[start:n].reshape(-1,AUX))
            holds=dict(n=len(test),mean=test.mean(0).tolist(),positive=(test>=0.).mean(0).tolist())
        z,y=trial.trials(values[:n],error[:n])
        scores=direction.logits(z,head)
        set_head,a=fit(scores[:,:,1],y)
        binary,b=fit(scores[:,:,0],y)
        heads.append((n,ref,head,set_head,binary))
        logs.append(dict(n=n,pooled=a,binary=b,previous=holds))
    return (base,heads),dict(impostor=logs,**stats)


def scores(model,x,e):
    base,heads=model
    prior=history.scores(base,x,e)
    stable=prior[:,:,history.METHODS.index("paired")]
    guard=prior[:,:,history.METHODS.index("guarded")]
    extra=np.empty((*stable.shape,7))
    start=0
    for head in heads:
        n=head[0]
        t,j=evaluate(head,x,e)
        extra[:,start:n,:6]=t[:,None]
        extra[:,start:n,6]=j[:,start:n]
        start=n
    z,d,o,k,b,s,who=np.moveaxis(extra,2,0)
    return np.stack((stable+z,stable,guard,stable+d,stable+o,stable+k,stable+b,stable+s,stable+who,
                     stable+t[:,:1],stable+np.minimum(z,0.),stable+np.maximum(z,0.),z,d,o,b),axis=2)


class Bank(RegisteredBank):
    version,methods,primary=VERSION,METHODS,PRIMARY
    input_shape,width,aux=INPUT,WIDTH,AUX
    measure=staticmethod(measure)
    calibrate=staticmethod(calibrate)
    scores=staticmethod(scores)
    combine=staticmethod(combine)
