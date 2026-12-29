"""Separate the common level of other identities from the concentration of peaks."""
import sys
import numpy as np
from scipy.special import logsumexp, expit

from experiments.pamf_phase2_practical.io import require
from . import aligned_alternate as alt
from .aligned_alternate import prev,local,SHAPE,paired,parent,base

SPACE=alt.SPACE+"-aggregate-v1"
BASE=("plane_margin","locked_plane","contrast","conditional","contrast_link","conditional_link",
      "locked_contrast","locked_conditional","log_background","log_fit")
MODES=("uniform","mean_other","median","trim_peak","dispersion","background","within",
       "ratio_pool","peak","paired","unpaired")
ARMS=BASE+MODES+tuple(a+"_rescue" for a in MODES)+tuple("locked_"+a for a in MODES)+(
    "rank_mean","rank_uniform","rank_paired","current_mean")
PRIMARY="locked_mean_other"
MAIN=MODES.index("mean_other")
SIZE=12+2*len(MODES)


def components(costs):
    within=-np.log(costs[1]+1.e-10)
    background=np.log(costs[3]+1.e-10)
    return np.stack((background+within,background,within),axis=-1)


def aggregate(x,mu,beta):
    # Exclude the external nominee from every alternative statistic.
    t=alt.omit((x[...,0]-mu)*beta)
    g=alt.omit(x[...,1])
    w=alt.omit(x[...,2])
    pooled=logsumexp(t,axis=-1)-np.log(t.shape[-1])
    mean=t.mean(-1)
    peak=t.max(-1)
    lower=(t.sum(-1)-peak)/(t.shape[-1]-1)
    return np.stack((pooled,mean,np.median(t,axis=-1),lower,pooled-mean,g.mean(-1),w.mean(-1),
                     logsumexp(g,axis=-1)-logsumexp(-w,axis=-1),peak),axis=-1)


def design(x):
    return x[...,[5,6,4]]


def direction(a,b,w,n,paired):
    delta=w@(b-a)
    def scatter(x):
        z=x-w@x
        return (z.T*w)@z
    cov=scatter(b-a) if paired else .5*(scatter(a)+scatter(b))
    reg=(n*cov+3.*np.diag(cov.diagonal()))/(n+3.)
    return np.linalg.solve(reg+np.eye(3)*1.e-10,delta)


def extend(x,directions):
    return np.concatenate((x,design(x)@directions.T),axis=-1)


def fit_trials(K,fields,features):
    n=len(fields)
    old,_=prev.calibrate(K,fields)
    control=old[:,[prev.MODES.index(a) for a in ("contrast","conditional")]]
    y=prev.witness(fields.reshape(-1,*SHAPE))
    a=local.channels(features,0)
    g=local.gram(a,a)
    probes,votes=[],[]
    for h in range(n):
        for f in range(5):
            tr,te,_,costs=alt.conditional_episode(K,y,n,h,f)
            probes.append(components(costs))
            m=local.Readout(g[:,tr][:,:,tr],4)
            p,_=m.apply(g[:,te][:,:,tr],g.diagonal(axis1=1,axis2=2)[:,te])
            votes.append(p)
    x=np.stack(probes).reshape(n,5,n,n-1,3)
    p=np.stack(votes).reshape(n,5,n,n-1)
    mu,beta=alt.temperatures(x)[:,0]
    scores=np.stack([aggregate(a,mu,beta) for a in x])
    u,m,w=alt.paired_trials(scores,p)
    directions=np.stack([direction(design(u),design(m),w,n,j) for j in (True,False)])
    u,m=extend(u,directions),extend(m,directions)
    cut=np.array([alt.quantile(s,w) for s in u.T])
    scale=np.sqrt(w@((u-w@u)**2)+1.e-10)
    stats=dict(slope=float(beta),paired_trials=len(w),support_false=(w@(u>=cut)).tolist(),
               support_recovery=(w@(m>=cut)).tolist(),mean_shift=(w@(m-u)).tolist(),
               paired_win=(w@((m>u)+.5*(m==u))).tolist(),directions=directions.tolist())
    return np.r_[control.ravel(),mu,beta,directions.ravel(),cut,scale],stats,x,p


def calibrate(K,fields,features):
    rule,stats,_,_=fit_trials(K,fields,features)
    return rule,stats


class Model(prev.Model):
    modes=MODES

    def __init__(self,bank,fields,rule):
        require(rule.shape==(SIZE,) and np.isfinite(rule).all() and (rule[2:4]>0).all()
                and rule[5]>=0 and (rule[-len(MODES):]>0).all(),"Invalid aggregate rule")
        self.rule=rule
        self.cut,self.scale=rule[:4].reshape(2,-1)
        self.mu,self.beta=rule[4:6]
        self.directions=rule[6:12].reshape(2,3)
        self.limits,self.spread=rule[12:].reshape(2,-1)
        self.gate=bank.gate
        self.fit=prev.Regressors(self.gate.gram.mean(0),prev.witness(fields.reshape(-1,*SHAPE)),5)

    def margins(self,x,z):
        scores,costs=self.fit.score(*self.inputs(x,z))
        original=scores[:,:,[prev.MODES.index(k) for k in ("contrast","conditional")]]
        evidence=components(costs)
        a=extend(aggregate(evidence,self.mu,self.beta),self.directions)
        return np.concatenate(((original-self.cut)/self.scale,evidence[:,:,1:],
                               (a-self.limits)/self.spread),axis=2)

    def deployed(self,x,z,j):
        cross,Y=self.inputs(x[None],z[None])
        scores,_=self.fit.score(cross,Y)
        r=scores[0,:,prev.MODES.index("conditional")]
        other=((r-self.mu)*self.beta)[np.arange(len(r))!=j]
        return ((r[j]-self.cut[1])/self.scale[1],
                (other.mean()-self.limits[MAIN])/self.spread[MAIN])


def update(previous,plane,z):
    require(z.shape==(*plane.shape,4+len(MODES)) and np.isfinite(z).all()
            and np.isfinite(plane).all(),"Invalid aggregate evidence")
    linked=plane[...,None]+np.tanh(.5*z[...,:2])
    a=z[...,4:]
    rescue=np.maximum(linked[...,1:2],np.tanh(.5*a))
    current=np.concatenate((plane[...,None],linked,rescue),axis=2)
    ranks=a[:,:,[MAIN,0,MODES.index("paired")]]
    # Reorder rejected scores without adding admissions or changing positive margins.
    soft=linked[...,1:2]
    ranked=np.where(soft<0,soft*(2*expit(-np.clip(ranks,-30.,30.))),soft)
    locked=np.concatenate((current,ranked),axis=2)
    if previous is not None:
        n=previous.shape[1]
        require(previous.shape==(len(z),n,len(ARMS)) and n<plane.shape[1],"Wrong prefix")
        cols=[ARMS.index("locked_"+k) for k in ("plane","contrast","conditional",*MODES)]
        cols.extend(ARMS.index(k) for k in ("rank_mean","rank_uniform","rank_paired"))
        locked[:,:n]=np.minimum(locked[:,:n],previous[:,:,cols])
    fresh=np.maximum(locked[:,:,2],np.tanh(.5*a[:,:,MAIN]))
    return np.concatenate((current[:,:,:1],locked[:,:,:1],z[:,:,:2],linked,locked[:,:,1:3],
                           z[:,:,2:],rescue,locked[:,:,3:],fresh[...,None]),axis=2)


class Bank(alt.Bank):
    verifier="aligned_aggregate"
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
