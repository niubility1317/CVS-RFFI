"""Estimate spectral identity scatter without any sample of the claimed transmitter."""
import sys
import numpy as np
from experiments.pamf_phase2_practical.io import require
from . import aligned_conditional as prev,aligned_aggregate as agg,aligned_difficulty as quality
from .aligned_conditional import SHAPE,paired,parent,base

SPACE=agg.SPACE+"-tangent-v1"
METRICS=("isometry","tangent","radial","phase_plane","tangent_moved","whiten","fisher",
         "uncorrected","trace_only","orientation","fisher_moved","scrambled",
         "tangent_fisher","radial_fisher","blend")
DIRECT=("contrast","conditional")+METRICS
MODES=DIRECT+("mean_other",)+quality.CHECKS
AUX=("mean_other","fisher_union","tangent_union")
ROUTES=DIRECT+AUX
ARMS=(("plane_margin","locked_plane")+MODES+tuple(a+"_link" for a in ROUTES)
      +tuple("locked_"+a for a in ROUTES))
PRIMARY="locked_fisher"
SIZE=agg.SIZE+6+2*len(DIRECT)
I=np.eye(3)


def vector(p):
    """Orthonormal coordinates of the traceless part, retaining the Frobenius norm."""
    return np.stack(((p[...,0]-p[...,1])/np.sqrt(2.),p[...,2],p[...,3]),axis=-1)


def trace(g):
    return g.trace(axis1=-2,axis2=-1)/3.


def regular(g,per_tone=False):
    mean=trace(g)
    if not per_tone:
        mean=mean.mean(1,keepdims=True)
    x=mean[...,None,None]
    prior=x/40.+1.e-10
    return (g+prior*I)/(x+prior)


def move(g):
    return np.roll(g.reshape(2,2,20,3,3),10,axis=2).reshape(g.shape)


def scatter(x):
    d,k=x.shape[:2]
    mu=x.mean(1)
    center=mu.mean(0)
    z=mu-center
    e=x-mu[:,None]
    between=np.einsum("dpfi,dpfj->pfij",z,z)/(d-1)
    within=np.einsum("dkpfi,dkpfj->pfij",e,e)/(d*(k-1))
    return center,within,between


def discriminants(x):
    d,k=x.shape[:2]
    center,w,b=scatter(x)
    # Shrink only the inverse noise metric. Subtract the unshrunk mean noise W/k.
    smooth=(d*w+3*trace(w)[...,None,None]*I)/(d+3.)+1.e-9*I
    s,u=np.linalg.eigh(smooth)
    inv=(u/np.sqrt(s)[...,None,:])@u.swapaxes(-2,-1)
    def metric(signal):
        val,v=np.linalg.eigh(inv@signal@inv)
        val=np.maximum(val,0.)
        gain=val/(1.+val)
        directions=inv@v
        return (directions*gain[...,None,:])@directions.swapaxes(-2,-1)
    return center,inv@inv,metric(b-w/k),metric(b)


def metrics(x):
    d,k=x.shape[:2]
    c,whiten,fisher,uncorrected=discriminants(x)
    axis=base.unit(c)
    radial=axis[...,None]*axis[...,None,:]
    tangent=I-radial
    # Keep the exact positions and sample distribution, break same-TX pairing across shots.
    mixed=x[(np.arange(d)[:,None]+np.arange(k))%d,np.arange(k)]
    sham=discriminants(mixed)[2]
    full=regular(fisher)
    mats=(np.broadcast_to(I,c.shape+(3,)),regular(tangent),regular(radial),
          np.broadcast_to(np.diag([0.,1.5,1.5]),radial.shape),regular(move(tangent)),regular(whiten),
          full,regular(uncorrected),trace(full)[...,None,None]*I,regular(fisher,True),move(full),
          regular(sham),regular(tangent@fisher@tangent),regular(radial@fisher@radial),.5*(full+I))
    return np.stack(mats)


class Evidence:
    def __init__(self,K,y,k):
        self.fit=prev.Regressors(K,y,k)
        self.n=self.fit.n
        x=vector(y).reshape(self.n,k,2,40,3)
        self.transforms=[metrics(np.delete(x,j,axis=0)).reshape(len(METRICS),-1) for j in range(self.n)]

    def claim(self,cross,y,j):
        a,b,*_=self.fit.predictions(cross,j)
        def energy(pred):
            e=y-pred.reshape(y.shape)
            z=vector(e)
            square=(z[...,None]*z[...,None,:]).reshape(len(y),-1)
            direct=prev.sq(e.reshape(len(y),-1))
            return np.column_stack((direct,np.maximum(square@self.transforms[j].T,0.)))
        return np.log(energy(b)+1.e-10)-np.log(energy(a)+1.e-10)

    def score(self,cross,y):
        original=base.response(self.fit.cos,y)
        extra=np.stack([self.claim(cross,y,j) for j in range(self.n)],axis=1)
        return np.concatenate((original[:,:,None],extra),axis=2)


def calibrate(K,fields,features,*,evidence=Evidence):
    n=len(fields)
    old,stats=agg.calibrate(K,fields,features)
    y=prev.witness(fields.reshape(-1,*SHAPE))
    ix=np.arange(n*5).reshape(n,5)
    folds=[]
    for f in range(5):
        tr=np.delete(ix,f,axis=1).ravel()
        te=ix[:,f]
        model=evidence(K[np.ix_(tr,tr)],y[tr],4)
        folds.append(model.score(K[np.ix_(te,tr)],y[te]))
    s=np.concatenate(folds)
    i,j=np.arange(n*5),np.tile(np.arange(n),5)
    correct=s[i,j].copy()
    s[i,j]=-np.inf
    rival=s.max(1)
    cut=.5*(correct.mean(0)+rival.mean(0))
    scale=np.sqrt(.5*(correct.var(0)+rival.var(0))+1.e-10)
    sd=np.sqrt(quality.quality(fields.reshape(-1,*SHAPE)).var(0)+1.e-10)
    stats.update(quality_scale=sd.tolist(),
                 support_gap=((correct-rival).mean(0)/scale).tolist(),
                 support_top=((correct>rival)+.5*(correct==rival)).mean(0).tolist())
    return np.r_[old,sd,cut,scale],stats


class Model:
    modes=MODES
    evidence=Evidence
    direct=DIRECT
    size=SIZE

    def __init__(self,bank,fields,rule):
        require(rule.shape==(self.size,) and np.isfinite(rule).all() and (rule[-len(self.direct):]>0).all()
                and rule[24]>0 and (rule[agg.SIZE:agg.SIZE+6]>0).all(),"Invalid fisher rule")
        self.rule=rule
        self.gate=bank.gate
        self.cut,self.scale=rule[agg.SIZE+6:].reshape(2,-1)
        self.fit=self.evidence(self.gate.gram.mean(0),prev.witness(fields.reshape(-1,*SHAPE)),5)

    def inputs(self,x,z):
        require(x.shape==(len(z),parent.DEPTH,320) and np.isfinite(x).all(),"Missing aligned pair")
        return self.gate.kernel(x,self.gate.bank)[0].mean(0),prev.witness(z)

    def margins(self,x,z):
        cross,y=self.inputs(x,z)
        scores=self.fit.score(cross,y)
        t=(scores[:,:,1]-self.rule[4])*self.rule[5]
        b=(t.sum(1,keepdims=True)-t)/(self.fit.n-1)
        b=(b-self.rule[13])/self.rule[24]
        measures=quality.quality(z)
        check=np.broadcast_to(measures[:,None],(*t.shape,6))
        return np.concatenate(((scores-self.cut)/self.scale,b[...,None],check),axis=2)

    def deployed(self,x,z,j):
        cross,y=self.inputs(x[None],z[None])
        k=DIRECT.index("fisher")
        return (self.fit.claim(cross,y,j)[0,k-1]-self.cut[k])/self.scale[k]


def update(history,plane,z):
    require(z.shape==(*plane.shape,len(MODES)) and np.isfinite(z).all() and np.isfinite(plane).all(),
            "Invalid fisher evidence")
    direct=plane[...,None]+np.tanh(.5*z[:,:,:len(DIRECT)])
    other=np.tanh(.5*z[:,:,len(DIRECT):len(DIRECT)+1])
    union=np.maximum(direct[:,:,[DIRECT.index(a) for a in ("conditional","fisher","tangent")]],other)
    local=np.concatenate((direct,union),axis=2)
    locked=np.concatenate((plane[:,:,None],local),axis=2)
    if history is not None:
        n=history.shape[1]
        require(history.shape==(len(z),n,len(ARMS)) and n<plane.shape[1],"Wrong prefix")
        cols=[ARMS.index("locked_"+name) for name in ("plane",*ROUTES)]
        locked[:,:n]=np.minimum(locked[:,:n],history[:,:,cols])
    return np.concatenate((plane[:,:,None],locked[:,:,:1],z,local,locked[:,:,1:]),axis=2)


class Bank(prev.Bank):
    verifier="aligned_tangent"
    space=SPACE
    arms=ARMS
    model_type=Model
    combine=staticmethod(update)

    def fit_rule(self,bank,fields):
        return calibrate(bank.gate.gram.mean(0),fields,bank.gate.bank)

    def make_model(self,bank,fields,rule):
        return Model(bank,fields,rule)


if __name__=="__main__":
    base.run(*sys.argv[1:],bank_type=Bank)
