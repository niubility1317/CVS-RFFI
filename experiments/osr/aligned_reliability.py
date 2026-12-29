"""Paired, identity-dependent evidence with packet quality as a slope modifier."""
import sys
import numpy as np
from experiments.pamf_phase2_practical.io import require
from . import aligned_difficulty as prev
from .aligned_difficulty import alt,SHAPE,paired,parent,base
from . import aligned_conditional as conditional

SPACE=prev.SPACE+"-reliability-v1"
CONTROL=("contrast","conditional","adjusted","mean_other","quality","residual","raw_quality","restored_quality")
EXTRA=("constant","coupled","balanced","hit_only","miss_only","claim_only","others_only",
       "raw_interaction","restored_interaction","rotated")
MODES=CONTROL+EXTRA+prev.CHECKS
ROUTES=CONTROL[:6]+("correct_both",)+EXTRA+("constant_union","coupled_union")
ARMS=(("plane_margin","locked_plane")+MODES+tuple(k+"_link" for k in ROUTES)
      +tuple("locked_"+k for k in ROUTES))
PRIMARY="locked_coupled"
SIZE=prev.SIZE+6+16*len(EXTRA)


def samples(x,p,q):
    """Pair the same held probe against two libraries with a single swapped identity."""
    n=len(x)
    u,m=alt.matching(n)
    h=(m[0],m[1],m[2],m[2])
    proposal=(n*p+1./(n-1))/(n+1)
    def weights(which):
        v=(proposal[u]*proposal[which]).reshape(n,(n-1)*(n-2),5)
        return (v/v.sum(1,keepdims=True)).ravel()/(5*n)
    return (x[h].reshape(-1,2),x[m].reshape(-1,2),x[u].reshape(-1,2),
            q[u[0]].reshape(-1,6),weights(h),weights(m))


def design(x,q):
    """No term depending only on quality survives the paired contrast."""
    return np.concatenate((x,(x[...,None]*q[...,None,:]).reshape(*x.shape[:-1],12)),axis=-1)


def learn(dh,dm,wh,wm,n,share,active):
    def equations(d,w):
        a=d[:,active]
        return (a.T*w)@a,w@a
    h,b=equations(dh,wh)
    m,e=equations(dm,wm)
    penalty=np.where(active<2,1.,6.)/n
    z=np.zeros(14)
    z[active]=np.linalg.solve(share*h+(1.-share)*m+np.diag(penalty),share*b+(1.-share)*e)
    return z


def fit(x,p,q):
    n=len(x)
    h,m,u,quality,wh,wm=samples(x,p,q)
    correct=design(h-u,quality)
    wrong=design(m-u,quality)
    idx=np.arange(14)
    def train(which,share=6./7.):
        return learn(correct,wrong,wh,wm,n,share,which)
    # The sham association changes only the within-device position used during fitting.
    offset=np.roll(quality.reshape(-1,5,6),1,axis=1).reshape(-1,6)
    rotated=learn(design(h-u,offset),design(m-u,offset),wh,wm,n,6./7.,idx)
    coeff=np.stack((train(idx[:2]),train(idx),train(idx,.5),train(idx,1.),train(idx,0.),
                    train(idx[[0,2,3,4,5,6,7]]),train(idx[[1,8,9,10,11,12,13]]),
                    train(idx[[0,1,2,3,4,8,9,10]]),train(idx[[0,1,5,6,7,11,12,13]]),rotated))
    # Use identical genuine-vs-absent weighting for every arm's frozen operating point.
    a=design(h,quality)@coeff.T
    b=design(u,quality)@coeff.T
    center=.5*(wh@a+wh@b)
    scale=np.sqrt(.5*(wh@((a-wh@a)**2)+wh@((b-wh@b)**2))+1.e-10)
    def win(d,w):
        z=d@coeff.T
        return (w@((z>0)+.5*(z==0))).tolist()
    return coeff,center,scale,dict(hit_win=win(correct,wh),miss_win=win(wrong,wm),
                                   coupled_slopes=coeff[1].tolist())


def calibrate(K,fields,features):
    n=len(fields)
    old,stats,x,p=prev.fit_trials(K,fields,features)
    q=prev.quality(fields.reshape(-1,*SHAPE)).reshape(n,5,6)
    sd=np.sqrt(q.var((0,1))+1.e-10)
    q=(q-q.mean((0,1)))/sd
    r=x[...,0]
    t=(r-old[4])*old[5]
    b=(t.sum(-1,keepdims=True)-t)/(n-2)
    # Keep the R134 and R142 evidence coordinates unchanged as the quality reference.
    j=prev.previous.MODES.index("mean_other")
    cut,spread=old[12:prev.previous.SIZE].reshape(2,-1)
    values=np.stack(((r-old[1])/old[3],(b-cut[j])/spread[j]),axis=-1)
    coeff,center,scale,info=fit(values,p,q)
    stats.update(quality_scale=sd.tolist(),reliability_modes=EXTRA,**info)
    return np.r_[old,sd,coeff.ravel(),center,scale],stats


class Model(prev.Model):
    modes=MODES

    def __init__(self,bank,fields,rule):
        require(rule.shape==(SIZE,) and np.isfinite(rule).all(),"Invalid reliability calibration")
        super().__init__(bank,fields,rule[:prev.SIZE])
        self.rule=rule
        self.sd=rule[prev.SIZE:prev.SIZE+6]
        self.coeff=rule[prev.SIZE+6:-2*len(EXTRA)].reshape(len(EXTRA),14)
        self.center,self.spread_new=rule[-2*len(EXTRA):].reshape(2,-1)
        require((self.sd>0).all() and (self.spread_new>0).all(),"Invalid scales")

    def margins(self,x,z):
        old=super().margins(x,z)
        v=old[:,:,[prev.MODES.index(k) for k in CONTROL]]
        checks=old[:,:,-6:]
        q=(checks-self.origin)/self.sd
        s=design(v[:,:,[1,3]],q)@self.coeff.T
        return np.concatenate((v,(s-self.center)/self.spread_new,checks),axis=2)

    def deployed(self,x,z,j):
        return self.margins(x[None],z[None])[0,j,MODES.index("coupled")]


def update(history,plane,z):
    require(z.shape==(*plane.shape,len(MODES)) and np.isfinite(z).all() and np.isfinite(plane).all(),
            "Invalid reliability evidence")
    claim=plane[...,None]+np.tanh(.5*z[:,:,:3])
    aux=np.tanh(.5*z[:,:,3:6])
    original=np.maximum(claim[:,:,1:2],aux)
    adjusted=np.maximum(claim[:,:,2:3],aux[:,:,2:3])
    extra=plane[...,None]+np.tanh(.5*z[:,:,len(CONTROL):-6])
    union=np.maximum(extra[:,:,:2],aux[:,:,:1])
    local=np.concatenate((claim,original,adjusted,extra,union),axis=2)
    locked=np.concatenate((plane[:,:,None],local),axis=2)
    if history is not None:
        n=history.shape[1]
        require(history.shape==(len(z),n,len(ARMS)) and n<plane.shape[1],"Wrong prefix")
        cols=[ARMS.index("locked_"+k) for k in ("plane",*ROUTES)]
        locked[:,:n]=np.minimum(locked[:,:n],history[:,:,cols])
    return np.concatenate((plane[:,:,None],locked[:,:,:1],z,local,locked[:,:,1:]),axis=2)


class Bank(conditional.Bank):
    verifier="aligned_reliability"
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
