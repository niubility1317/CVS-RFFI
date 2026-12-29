"""Score conditional spectral predictions by frequency and by projector direction."""
import sys
import numpy as np
from experiments.pamf_phase2_practical.io import require
from . import aligned_conditional as prev
from .aligned_conditional import SHAPE,paired,parent,base

SPACE=prev.SPACE+"-directional-v1"
MODES=("contrast","conditional","absolute","paths","bands","interleaved","tones","angular",
       "vmf_global","vmf_band","vmf_moved","vmf_tone","vmf_linear")
LINKS=tuple(m for m in MODES if m!="absolute")
ARMS=(("plane_margin","locked_plane")+MODES+tuple(a+"_link" for a in LINKS)
      +tuple("locked_"+a for a in LINKS))
PRIMARY="locked_vmf_band"
EPS=1.e-10


def sphere(x):
    """Packed Hermitian projector -> three real traceless coordinates per tone."""
    p=x.reshape(len(x),80,4)
    return np.stack((p[...,0]-p[...,1],np.sqrt(2.)*p[...,2],np.sqrt(2.)*p[...,3]),axis=-1)


def log_volume(t):
    """log(sinh(t)/t) on the nonnegative half-line with its continuous zero limit."""
    z=np.maximum(t,1.e-5)
    return np.where(t<1.e-5,t*t/6.,z+np.log(-np.expm1(-2.*z))-np.log(2.*z))


def slope(t):
    z=np.maximum(t,1.e-4)
    return np.where(t<1.e-4,t*(1./3.-t*t/45.),1./np.tanh(z)-1./z)


def fit_strength(y,a,b,n,width):
    """Per group minimize n times mean negative log likelihood plus kappa.

    The two predictions share a concentration coefficient, applied to their
    unnormalized natural directions. Zero observations have no orientation.
    """
    obs=np.concatenate((y,y))
    predictors=np.concatenate((a,b))
    shape=(-1,80//width,width)
    valid=(prev.sq(obs)>0).reshape(shape)
    norms=np.linalg.norm(predictors,axis=-1).reshape(shape)
    dots=(obs*predictors).sum(-1).reshape(shape)
    count=valid.sum((0,2))
    target=(dots*valid).sum((0,2))-count/n
    active=(target>0)&(count>0)
    lo=np.zeros_like(target)
    hi=np.where(active,float(n),0.)
    for _ in range(40):
        mid=(lo+hi)*.5
        grad=(norms*slope(norms*mid[None,:,None])*valid).sum((0,2))-target
        lo=np.where(grad<0,mid,lo)
        hi=np.where(grad<0,hi,mid)
    return np.repeat((lo+hi)*.5,width)


def vmf(y,a,b,kappa):
    pa=(y*a).sum(-1)
    pb=(y*b).sum(-1)
    ra=np.linalg.norm(a,axis=-1)
    rb=np.linalg.norm(b,axis=-1)
    value=(pa-pb)*kappa-log_volume(kappa*ra)+log_volume(kappa*rb)
    return np.where(prev.sq(y)>0,value,0.).mean(-1)


def grouped(w,g,width,interleave=False):
    if interleave:
        # Each sign of frequency has 20 tones per path. Keep groups within it.
        def split(x):
            return x.reshape(len(x),4,width,20//width).sum(2)
    else:
        def split(x):
            return x.reshape(len(x),-1,width).sum(-1)
    return (np.log(split(g)+EPS)-np.log(split(w)+EPS)).reshape(len(w),-1).mean(1)


def score_claim(y,own,null,weights):
    a,b=sphere(own),sphere(null)
    z=sphere(y)
    w=prev.sq((y-own).reshape(len(y),80,4))
    g=prev.sq((y-null).reshape(len(y),80,4))
    # Preserve the R134 floating point summation order in the pooled controls.
    lw=np.log(prev.sq(y-own)+EPS)
    lg=np.log(prev.sq(y-null)+EPS)
    angular=((base.unit(a)-base.unit(b))*z).sum(-1).mean(1)
    linear=((a-b)*z).sum(-1)
    moved=np.roll(weights[1].reshape(4,20),10,axis=1).reshape(80)
    return np.stack((lg-lw,-lw,grouped(w,g,40),grouped(w,g,5),grouped(w,g,5,True),
                     grouped(w,g,1),angular,vmf(z,a,b,weights[0]),vmf(z,a,b,weights[1]),
                     vmf(z,a,b,moved),vmf(z,a,b,weights[2]),(linear*weights[1]).mean(1)),axis=1)


def raw_scores(fit,cross,Y,weights):
    y=Y.reshape(len(Y),-1)
    names=[]
    for j in range(fit.n):
        own,null,*_=fit.predictions(cross,j)
        names.append(score_claim(y,own,null,weights))
    return np.concatenate((base.response(fit.cos,Y)[:,:,None],np.stack(names,axis=1)),axis=2)


def calibrate(gram,fields):
    n=len(fields)
    observed,own,null=[],[],[]
    # Store only held predictions for the matching identity, not all probe models.
    for fit,cross,Y in prev.held_banks(gram,fields):
        observed.append(sphere(Y))
        for j in range(n):
            a,b,*_=fit.predictions(cross[j:j+1],j)
            own.append(sphere(a))
            null.append(sphere(b))
    y,u,v=map(np.concatenate,(observed,own,null))
    weights=np.stack([fit_strength(y,u,v,n,width) for width in (80,5,1)])
    folds=[raw_scores(fit,cross,Y,weights) for fit,cross,Y in prev.held_banks(gram,fields)]
    scores=np.concatenate(folds)
    i,label=np.arange(n*5),np.tile(np.arange(n),5)
    pos=scores[i,label].copy()
    scores[i,label]=-np.inf
    rival=scores.max(1)
    cut=(pos.mean(0)+rival.mean(0))*.5
    scale=np.sqrt(.5*(pos.var(0)+rival.var(0))+1.e-10)
    stats=dict(support_top=((pos>rival)+.5*(pos==rival)).mean(0).tolist(),
               global_kappa=float(weights[0,0]),band_kappa=weights[1,::5].tolist(),
               zero_tones=int((weights[2]==0).sum()))
    return np.r_[weights.ravel(),cut,scale],stats


class Model(prev.Model):
    modes=MODES

    def __init__(self,bank,fields,rule):
        require(rule.shape==(240+2*len(MODES),) and np.isfinite(rule).all()
                and np.all(rule[:240]>=0) and np.all(rule[-len(MODES):]>0),
                "Invalid directional model")
        self.rule=rule
        self.gate=bank.gate
        self.fit=prev.Regressors(self.gate.gram.mean(0),prev.witness(fields.reshape(-1,*SHAPE)),5)
        self.weights=rule[:240].reshape(3,80)
        self.cut,self.scale=rule[240:].reshape(2,-1)

    def margins(self,x,z):
        values=raw_scores(self.fit,*self.inputs(x,z),self.weights)
        return (values-self.cut)/self.scale

    def deployed(self,x,z,j):
        cross,Y=self.inputs(x[None],z[None])
        a,b,*_=self.fit.predictions(cross,j)
        raw=vmf(sphere(Y),sphere(a),sphere(b),self.weights[1])[0]
        ix=MODES.index("vmf_band")
        return (raw-self.cut[ix])/self.scale[ix]


def update(previous,plane,z):
    return base.update(previous,plane,z,modes=MODES,linked=LINKS,arms=ARMS)


class Bank(prev.Bank):
    verifier="aligned_directional"
    space=SPACE
    arms=ARMS
    model_type=Model
    combine=staticmethod(update)

    def fit_rule(self,bank,fields):
        return calibrate(bank.gate.gram.mean(0),fields)

    def make_model(self,bank,fields,rule):
        return Model(bank,fields,rule)


if __name__=="__main__":
    base.run(*sys.argv[1:],bank_type=Bank)
