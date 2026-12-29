"""Bound residual scales in a claim-conditioned verification likelihood ratio."""
import sys
import numpy as np
from experiments.pamf_phase2_practical.io import require
from . import aligned_conditional as prev
from .aligned_conditional import paired,parent,base,SHAPE

SPACE=prev.SPACE+"-scale-bounds-v1"
MODES=("contrast","conditional","absolute","fixed","upper","lower","dual",
       "relative","recentered","relative_recentered")
LINKS=MODES
ARMS=(("plane_margin","locked_plane")+MODES+tuple(a+"_link" for a in LINKS)
      +tuple("locked_"+a for a in LINKS))
PRIMARY="locked_dual"
EPS=1.e-10


def other_median(w):
    """Per sample, omit each claim in turn; no across-query statistics."""
    require(w.ndim==2 and w.shape[1]>=3,"Missing rival errors")
    n=w.shape[1]
    return np.median(np.broadcast_to(w[:,None,:],(len(w),n,n))[:,~np.eye(n,dtype=bool)]
                     .reshape(len(w),n,n-1),axis=2)


def penalty(t):
    """Excess Gaussian negative log likelihood in units of d/2."""
    return np.maximum(t-1.-np.log(t),0.)


def corrections(w,g,upper,lower):
    # Profile the claimed variance on (0,upper], and background on [lower,+inf).
    # w,g include a positive noise floor. Bounds are on the total residual energy.
    debit=penalty(np.maximum(w/upper,1.))
    credit=penalty(np.minimum(g/lower,1.))
    return debit,credit


def values(cosine,w,g,bounds):
    cap,floor,relative_cap,relative_floor=bounds
    lw,lg=np.log(w),np.log(g)
    ratio=lg-lw
    debit,credit=corrections(w,g,cap,floor)
    quality=other_median(w)
    d,c=corrections(w,g,relative_cap*quality,relative_floor*quality)
    dual=ratio-debit+credit
    relative=ratio-d+c
    return np.stack((cosine,ratio,-lw,g-w,ratio-debit,ratio+credit,
                     dual,relative,dual,relative),axis=2)


def calibrate(gram,fields):
    n=len(fields)
    folded=list(prev.held_positions(gram,fields))
    cos=np.concatenate([scores[:,:,0] for scores,_ in folded])
    w=np.concatenate([errors[1] for _,errors in folded])+EPS
    g=np.concatenate([errors[3] for _,errors in folded])+EPS
    i,label=np.arange(n*5),np.tile(np.arange(n),5)
    genuine=w[i,label]
    # For the true claim the background regression and its reference center
    # were estimated entirely without this identity.
    absent=g[i,label]
    noise=other_median(w)[i,label]
    bounds=np.array([np.quantile(genuine,.90),np.quantile(absent,.10),
                     np.quantile(genuine/noise,.90),np.quantile(absent/noise,.10)])
    data=values(cos,w,g,bounds)
    pos=data[i,label].copy()
    data[i,label]=-np.inf
    rival=data.max(1)
    cut=.5*(pos.mean(0)+rival.mean(0))
    scale=np.sqrt(.5*(pos.var(0)+rival.var(0))+1.e-10)
    # Hold the R134 center and scale fixed for the controlled interventions.
    orig=MODES.index("conditional")
    for name in ("upper","lower","dual","relative"):
        j=MODES.index(name)
        cut[j],scale[j]=cut[orig],scale[orig]
    info=dict(support_top=((pos>rival)+.5*(pos==rival)).mean(0).tolist(),
              upper=float(bounds[0]),lower=float(bounds[1]),relative_upper=float(bounds[2]),
              relative_lower=float(bounds[3]),samples=len(pos))
    return np.r_[bounds,cut,scale],info


class Model(prev.Model):
    modes=MODES

    def __init__(self,bank,fields,rule):
        require(rule.shape==(4+2*len(MODES),) and np.isfinite(rule).all()
                and np.all(rule[:4]>0) and np.all(rule[-len(MODES):]>0),
                "Invalid scale summary")
        self.rule=rule
        self.gate=bank.gate
        self.fit=prev.Regressors(self.gate.gram.mean(0),prev.witness(fields.reshape(-1,*SHAPE)),5)

    def margins(self,x,z):
        scores,costs=self.fit.score(*self.inputs(x,z))
        raw=values(scores[:,:,0],costs[1]+EPS,costs[3]+EPS,self.rule[:4])
        cut,scale=self.rule[4:].reshape(2,-1)
        return (raw-cut)/scale

    def deployed(self,x,z,j):
        cross,Y=self.inputs(x[None],z[None])
        _,w,_,g,*_=self.fit.errors(cross,Y.reshape(1,-1),j)
        w,g=w+EPS,g+EPS
        debit,credit=corrections(w,g,*self.rule[:2])
        v=(np.log(g)-np.log(w)-debit+credit)[0]
        cut,scale=self.rule[4:].reshape(2,-1)
        col=MODES.index("dual")
        return (v-cut[col])/scale[col]


def update(previous,plane,z):
    return base.update(previous,plane,z,modes=MODES,linked=LINKS,arms=ARMS)


class Bank(prev.Bank):
    verifier="aligned_envelope"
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
