"""Hold the prior spectral axis fixed inside a current registration for matched updates."""
import sys
import numpy as np
from experiments.pamf_phase2_practical.io import require
from . import aligned_tangent as prev
from .aligned_tangent import SHAPE,paired,parent,base,agg,quality,I,regular,vector
from . import aligned_conditional as cond

SPACE=prev.SPACE+"-axis-update-v1"
METRICS=("tangent","birth","first","prior","stable","stable_prior","constant_shrink",
         "jackknife","axis_moved","radial")
DIRECT=("contrast","conditional")+METRICS
SHARED=("prior_shared","birth_shared","stable_prior_shared")
MODES=DIRECT+SHARED+("mean_other",)+quality.CHECKS
ROUTES=DIRECT+SHARED+("mean_other","tangent_union","stable_union")
DYNAMIC=("axis_update","reverse_update","relax_only","tighten_only","stable_update","union_update")
ARMS=(("plane_margin","locked_plane")+MODES+tuple(a+"_link" for a in ROUTES)
      +tuple("locked_"+a for a in ROUTES)+DYNAMIC)
PRIMARY="axis_update"
SIZE=agg.SIZE+6+2*len(DIRECT)


def outer(a):
    return a[...,None]*a[...,None,:]


def axes(means):
    """Positive-part estimate of the signal fraction in a mean of device means."""
    d=len(means)
    center=means.mean(0)
    u=base.unit(center)
    var=np.sum((means-center)**2,axis=(0,3))/(d*(d-1))
    strength=np.sum(center**2,axis=-1)
    reliability=np.maximum(1.-var/np.maximum(strength,1.e-12),0.)
    return u,reliability


def estimate(means,j,counts):
    n=len(means)
    other=np.arange(n)!=j
    born=next(c for c in counts if j<c)
    previous=counts[-2] if len(counts)>1 else n
    def prefix(c):
        return axes(means[:c][other[:c]])
    now,h=prefix(n)
    last,g=prefix(previous)
    birth,_=prefix(born)
    first,_=prefix(counts[0])
    x=means[other]
    jack=base.unit(x.sum(0)-x)
    r=outer(now)
    cos=np.clip(abs((last*now).sum(-1)),0.,1.)
    angle=np.degrees(np.arccos(cos))
    mats=(I-r,I-outer(birth),I-outer(first),I-outer(last),I-h[...,None,None]*r,
          I-g[...,None,None]*outer(last),I-h.mean(1,keepdims=True)[...,None,None]*r,
          I-outer(jack).mean(0),I-prev.move(r),r)
    return np.stack([regular(a) for a in mats]),angle,h


class Evidence(prev.Evidence):
    def __init__(self,K,y,k,counts):
        self.fit=cond.Regressors(K,y,k)
        self.n=self.fit.n
        require(counts[-1]==self.n and counts[0]>=4 and np.all(np.diff(counts)>0),"Invalid prefixes")
        means=vector(y).reshape(self.n,k,2,40,3).mean(1)
        plans,angles,confidence=zip(*(estimate(means,j,counts) for j in range(self.n)))
        self.transforms=[a.reshape(len(METRICS),-1) for a in plans]
        self.angles=np.stack(angles)
        self.confidence=np.stack(confidence)


def calibrate(bank,fields):
    K,features=bank.gate.gram.mean(0),bank.gate.bank
    counts=bank.gate.counts
    n=len(fields)
    old,stats=agg.calibrate(K,fields,features)
    y=cond.witness(fields.reshape(-1,*SHAPE))
    ix=np.arange(n*5).reshape(n,5)
    folds=[]
    for f in range(5):
        tr=np.delete(ix,f,axis=1).ravel()
        te=ix[:,f]
        model=Evidence(K[np.ix_(tr,tr)],y[tr],4,counts)
        folds.append(model.score(K[np.ix_(te,tr)],y[te]))
    s=np.concatenate(folds)
    i,j=np.arange(n*5),np.tile(np.arange(n),5)
    correct=s[i,j].copy()
    s[i,j]=-np.inf
    rival=s.max(1)
    cut=.5*(correct.mean(0)+rival.mean(0))
    scale=np.sqrt(.5*(correct.var(0)+rival.var(0))+1.e-10)
    sd=np.sqrt(quality.quality(fields.reshape(-1,*SHAPE)).var(0)+1.e-10)
    fit=Evidence(K,y,5,counts)
    previous=counts[-2] if len(counts)>1 else n
    angle=fit.angles[:previous]
    stats.update(quality_scale=sd.tolist(),support_gap=((correct-rival).mean(0)/scale).tolist(),
                 mean_angle=angle.mean((0,2)).tolist(),p95_angle=np.quantile(angle,.95,axis=(0,2)).tolist(),
                 reliability=fit.confidence.mean((0,2)).tolist())
    return np.r_[old,sd,cut,scale],stats


class Model(prev.Model):
    modes=MODES

    def __init__(self,bank,fields,rule):
        require(rule.shape==(SIZE,) and np.isfinite(rule).all() and (rule[-len(DIRECT):]>0).all()
                and rule[24]>0 and (rule[agg.SIZE:agg.SIZE+6]>0).all(),"Invalid axis rule")
        self.rule=rule
        self.gate=bank.gate
        self.cut,self.scale=rule[agg.SIZE+6:].reshape(2,-1)
        self.fit=Evidence(self.gate.gram.mean(0),cond.witness(fields.reshape(-1,*SHAPE)),5,self.gate.counts)

    def normalize(self,scores):
        measured=[DIRECT.index(k) for k in ("prior","birth","stable_prior")]
        reference=[DIRECT.index(k) for k in ("tangent","tangent","stable")]
        same=(scores[...,measured]-self.cut[reference])/self.scale[reference]
        return np.concatenate(((scores-self.cut)/self.scale,same),axis=-1)

    def margins(self,x,z):
        cross,y=self.inputs(x,z)
        scores=self.fit.score(cross,y)
        t=(scores[:,:,1]-self.rule[4])*self.rule[5]
        b=(t.sum(1,keepdims=True)-t)/(self.fit.n-1)
        b=(b-self.rule[13])/self.rule[24]
        check=np.broadcast_to(quality.quality(z)[:,None],(*t.shape,6))
        return np.concatenate((self.normalize(scores),b[...,None],check),axis=2)

    def deployed(self,x,z,j):
        cross,y=self.inputs(x[None],z[None])
        raw=self.fit.claim(cross,y,j)[0]
        k=DIRECT.index("tangent")
        return (raw[[k-1,DIRECT.index("prior")-1]]-self.cut[k])/self.scale[k]


def revise(history,current,old_axis):
    # Replace the spectral direction after tightening the score under the older axis.
    return np.minimum(history,old_axis)+(current-old_axis)


def update(history,plane,z):
    require(z.shape==(*plane.shape,len(MODES)) and np.isfinite(z).all() and np.isfinite(plane).all(),
            "Invalid axis evidence")
    direct=plane[...,None]+np.tanh(.5*z[:,:,:len(DIRECT)+len(SHARED)])
    def col(key):
        return direct[:,:,MODES.index(key)]
    other=np.tanh(.5*z[:,:,MODES.index("mean_other")])
    union=np.maximum(direct[:,:,[MODES.index(a) for a in ("conditional","tangent","stable")]],other[:,:,None])
    local=np.concatenate((direct,union),axis=2)
    locked=np.concatenate((plane[:,:,None],local),axis=2)
    a,b=col("tangent"),col("prior_shared")
    c,d=col("stable"),col("stable_prior_shared")
    u,v=np.maximum(a,other),np.maximum(b,other)
    dynamic=np.stack((a,a,a,a,c,u),axis=-1)
    if history is not None:
        n=history.shape[1]
        require(history.shape==(len(z),n,len(ARMS)) and n<plane.shape[1],"Wrong prefix")
        cols=[ARMS.index("locked_"+name) for name in ("plane",*ROUTES)]
        locked[:,:n]=np.minimum(locked[:,:n],history[:,:,cols])
        past=history[:,:,[ARMS.index(k) for k in DYNAMIC]]
        delta=(a-b)[:,:n]
        dynamic[:,:n,0]=revise(past[:,:,0],a[:,:n],b[:,:n])
        dynamic[:,:n,1]=np.minimum(a[:,:n],past[:,:,1]-delta)
        dynamic[:,:n,2]=np.minimum(a[:,:n],past[:,:,2]+np.maximum(delta,0.))
        dynamic[:,:n,3]=np.minimum(a[:,:n],past[:,:,3]+np.minimum(delta,0.))
        dynamic[:,:n,4]=revise(past[:,:,4],c[:,:n],d[:,:n])
        dynamic[:,:n,5]=revise(past[:,:,5],u[:,:n],v[:,:n])
    return np.concatenate((plane[:,:,None],locked[:,:,:1],z,local,locked[:,:,1:],dynamic),axis=2)


class Bank(cond.Bank):
    verifier="aligned_axis_update"
    space=SPACE
    arms=ARMS
    model_type=Model
    combine=staticmethod(update)

    def fit_rule(self,bank,fields):
        return calibrate(bank,fields)

    def make_model(self,bank,fields,rule):
        return Model(bank,fields,rule)

    def verify_claim(self,feature,fields,name,*,space):
        require(space==parent.SPACE and feature.shape==(parent.DEPTH,320)
                and fields.shape==SHAPE and np.isfinite(fields).all(),"Expected one aligned descriptor")
        j=self.names.index(name)
        score=None
        for bank,model in self.stages:
            if j>=len(bank.names):
                continue
            s,_,_,z=bank.gate.full(feature[None])
            plane=bank.table(s,z)[0,j,2]
            current,old=plane+np.tanh(.5*model.deployed(feature,fields,j))
            score=float(current if score is None else revise(score,current,old))
        require(np.isfinite(score),"Nonfinite decision")
        return dict(candidate=name,margin=score,accepted=score>=0,output=name if score>=0 else None)


if __name__=="__main__":
    base.run(*sys.argv[1:],bank_type=Bank)
