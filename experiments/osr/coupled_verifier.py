"""Same probe, same wrong nomination, equal-size galleries with and without the true identity."""
import numpy as np
from scipy.special import logsumexp
from experiments.pamf_phase2_practical.io import require
from . import renewal_verifier as prev
from .renewal_verifier import base

SPACE="osr-coupled-nomination-v1"
MODES=prev.MODES
EXTRAS=("matched","marginal","random","peak","average")
TERMS=EXTRAS+("unscaled","unchanged")
POLICIES=("live","floor","renew","select","relax")
RULES=tuple(action+"_"+key for action in POLICIES for key in TERMS)
ARMS=prev.ARMS+tuple("delta_"+k for k in EXTRAS)+("new_enrichment",)+RULES
PRIMARY="select_matched"


def statistics(lr):
    n=lr.shape[1]
    other=np.where(np.eye(n,dtype=bool),-np.inf,lr[:,None,:])
    return np.stack((lr,logsumexp(other,axis=2)-np.log(n-1.),other.max(2),
                     (lr.sum(1,keepdims=True)-lr)/(n-1.)),axis=-1)


def exchanges(folds,cut,n):
    """Axes are support position, omitted name, probe identity, proposed name."""
    x=np.zeros((5,n,n,n,4))
    votes=np.zeros((5,n,n,n,6))
    for t,(z,_,_,keep,k) in enumerate(folds):
        f=t%5
        lr=prev.Bank.evidence(z,None,0,cut)[:,:,2]
        x[f,k][:,keep]=statistics(lr)
        wins=z==z.max(-1,keepdims=True)
        votes[f,k][:,keep]=(wins/wins.sum(-1,keepdims=True)).transpose(0,2,1)
    i,k,j=np.indices((n,n,n))
    i,k,j=(a[(i!=k)&(i!=j)&(j!=k)] for a in (i,k,j))
    positive=x[:,k,i,j]
    negative=x[:,i,i,j]
    # Joint mass under maximal coupling within each view. The shrinkage term is one
    # pseudo-device uniformly proposing any of the n-2 common incorrect names.
    agreement=np.minimum(votes[:,k,i,j],votes[:,i,i,j]).mean(-1)
    weight=(n*agreement+1./(n-2))/(n+1.)
    return positive.reshape(-1,4),negative.reshape(-1,4),weight.ravel(),float(agreement.sum()/(5*n*(n-1)))


def projection(a,b,weights,axis,conditional=True):
    """Shared covariance Gaussian contrast for a statistic given the proposed score."""
    p=weights/weights.sum()
    def moments(x):
        x=x[:,[0,axis]]
        mu=p@x
        z=x-mu
        return mu,(z.T*p)@z
    gap,S,mid=prev.sel.pair(moments(a),moments(b))
    beta=S[0,1]/max(S[0,0],1.e-10) if conditional else 0.
    v=np.array([-beta,1.])
    diff=gap@v
    var=v@S@v
    w=v*diff/max(var,1.e-10)
    return [-w@mid,*w],dict(gap=float(diff),deviation=float(np.sqrt(max(var,0.))),slope=float(beta))


def calibrate(K,old):
    prior,stats=prev.calibrate(K,old)
    n=K.shape[1]//5
    a,b,wt,mass=exchanges(base.support_folds(K,old),prior,n)
    params=[]
    info={}
    for key,col in zip(EXTRAS,(1,1,1,2,3),strict=True):
        coeff,record=projection(a,b,np.ones_like(wt) if key=="random" else wt,col,key!="marginal")
        params.append(coeff)
        info[key]=record
    result=np.vstack((prior,params))
    require(np.isfinite(result).all() and result.shape==(14,3),"Bad paired nomination state")
    return result,dict(**stats,matched_mass=mass,exchanges=len(wt),projections=info)


def local(claim,rescue,lr,old,cut):
    n=lr.shape[1]
    info=statistics(lr)
    theta=cut[9:]
    delta=theta[:,0]+lr[:,:,None]*theta[:,1]+info[:,:,[1,1,1,2,3]]*theta[:,2]
    adjustment=np.concatenate((delta,info[:,:,1:2],np.zeros_like(info[:,:,:1])),axis=-1)
    now=np.maximum(claim[:,:,None],np.tanh(.5*(rescue[:,:,None]+adjustment)))
    lift=np.zeros_like(lr)
    if old:
        front=np.where(np.eye(old,dtype=bool),-np.inf,lr[:,None,:old])
        lift[:,:old]=(logsumexp(lr[:,old:],axis=1,keepdims=True)-np.log(n-old)
                      -logsumexp(front,axis=-1)+np.log(old-1))
    # The unchanged control keeps the previous local rule and uses the matched test for reopening.
    signal=np.concatenate((adjustment[:,:,:-1],delta[:,:,:1]),axis=-1)
    gate=np.tanh(.5*np.minimum(rescue[:,:,None],signal))
    selective=np.minimum(gate,np.tanh(.5*lift[:,:,None]))
    require(all(np.isfinite(x).all() for x in (now,gate,selective)),"Nonfinite exchange score")
    return now,delta,lift,gate,selective


def revise(mode,last,now,gate,selective,old,n):
    if mode in ("select","relax"):
        return np.minimum(now,np.maximum(last,selective if mode=="select" else gate))
    return prev.blend(mode,last,now,old,n)


def update(history,controls,values,*,modes,cut):
    old=0 if history is None else history.shape[1]
    n=values.shape[1]
    ref=prev.update(None if not old else history[:,:,:len(prev.ARMS)],controls,values,modes=modes,cut=cut[:9])
    claim=controls[:,:,base.REFERENCE.index("tangent_link")]
    rescue=controls[:,:,base.REFERENCE.index("clipped")]
    now,delta,lift,gate,selective=local(claim,rescue,values[:,:,2],old,cut)
    result=[ref,delta,lift[:,:,None]]
    for mode in POLICIES:
        x=now.copy()
        if old:
            cols=[ARMS.index(mode+"_"+name) for name in TERMS]
            x[:,:old]=revise(mode,history[:,:old,cols],now[:,:old],gate[:,:old],selective[:,:old],old,n)
        result.append(x)
    return np.concatenate(result,axis=-1)


class Bank(prev.Bank):
    version=SPACE
    shape=(14,3)
    rules=prev.RULES+RULES
    fit=staticmethod(calibrate)
    update_gallery=staticmethod(update)

    def verify(self,name,frames,*,space,arm=PRIMARY):
        if arm in prev.RULES or arm==base.BASELINE:
            return super().verify(name,frames,space=space,arm=arm)
        require(space and space==self.space and name in self.names and arm in RULES,"Wrong space or nomination")
        j=self.names.index(name)
        mode,key=arm.split("_",1)
        col=TERMS.index(key)
        old=0
        score=None
        for n,cut,frame in zip(self.sizes,self.cuts,frames,strict=True):
            if j<n:
                z,c,r=frame
                require(z.shape==(6,n) and c.shape==r.shape==(n,),"Bad nomination frame")
                lr=self.evidence(z[None],None,old,cut)[:,:,2]
                x,_,_,gate,selective=local(c[None],r[None],lr,old,cut)
                v=x[0,j,col]
                score=v if score is None else revise(mode,score,v,gate[0,j,col],selective[0,j,col],old,n)
            old=n
        require(score is not None and np.isfinite(score),"Missing exchange decision")
        return dict(candidate=name,margin=float(score),accepted=bool(score>=0),output=name if score>=0 else None)
