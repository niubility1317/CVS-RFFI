"""Estimate packet-level variation only from registration and the current preamble."""
import sys
import numpy as np
from experiments.pamf_phase2_practical.io import require
from . import aligned_aggregate as previous
from .aligned_aggregate import prev,alt,SHAPE,paired,parent,base

SPACE=previous.SPACE+"-difficulty-v1"
CLAIMS=("contrast","conditional","adjusted","hit_adjusted","rival_adjusted")
AUX=("quality","raw_quality","restored_quality","residual","raw_residual","restored_residual",
     "between_residual","reverse_residual")
CHECKS=("raw_drift","raw_leak","raw_ratio","restored_drift","restored_leak","restored_ratio")
MODES=CLAIMS+("uniform","mean_other")+AUX+CHECKS
ROUTES=CLAIMS+("uniform","mean_other")+AUX+("correct_both","adjusted_mean")
ARMS=(("plane_margin","locked_plane")+MODES+tuple(a+"_link" for a in ROUTES)
      +tuple("locked_"+a for a in ROUTES))
PRIMARY="locked_correct_both"
SIZE=previous.SIZE+6+7*6+2*(3+len(AUX))


def quality(fields):
    """Per path: active repeat error, inactive power and first vs late contrast."""
    require(fields.shape[1:]==SHAPE and np.isfinite(fields).all(),"Expected paired spectral blocks")
    a,b,c=np.moveaxis(fields.astype(np.complex128),-1,0)
    def logpower(p):
        return np.log(np.mean(abs(p)**2,axis=-1)+1.e-12)
    s=base.ACTIVE
    early=np.concatenate((a[:,:,s],b[:,:,s]),axis=2)
    quiet=np.concatenate((a[:,:,~s],b[:,:,~s]),axis=2)
    drift=logpower((a-b)[:,:,s]/np.sqrt(2.))-logpower(early)
    leak=logpower(quiet)-logpower(early)
    ratio=logpower((a-b)[:,:,~s]/np.sqrt(2.))-logpower((a+b-2*c)[:,:,~s]/np.sqrt(6.))
    return np.stack((drift,leak,ratio),axis=-1).reshape(len(fields),6)


def slope(q,y,subset=slice(None),between=False):
    n=len(q)
    def project(x):
        if between:
            return x.mean(1)-x.mean((0,1))
        return (x-x.mean(1,keepdims=True)).reshape(n*5,*x.shape[2:])
    u,v=project(q)[:,subset],project(y)
    g=u.T@u
    d=len(g)
    ridge=(d/n)*np.diag(g.diagonal())+np.eye(d)*1.e-10
    coef=np.zeros(6)
    coef[subset]=np.linalg.solve(g+ridge,u.T@v)
    return coef


def auxiliary(b,shift):
    full,raw,restored,between=np.moveaxis(shift[...,:4],-1,0)
    return np.stack((full+0*b,raw+0*b,restored+0*b,b-full,b-raw,b-restored,b-between,b+full),axis=-1)


def fit_trials(K,fields,features):
    n=len(fields)
    old,stats,x,p=previous.fit_trials(K,fields,features)
    q=quality(fields.reshape(-1,*SHAPE)).reshape(n,5,6)
    mu=q.mean((0,1))
    q=q-mu
    # B averaged over excluded names equals mean(t) over the absent-device library.
    t=(x[...,0]-old[4])*old[5]
    response=t[:,:,-1].mean(2)
    held=np.stack([s[:,:,prev.MODES.index("conditional")] for s,_ in prev.held_positions(K,fields)])
    names=np.arange(n)
    hit=held[:,names,names].T.copy()
    held[:,names,names]=-np.inf
    rival=held.max(2).T
    coefs=np.stack((slope(q,response),slope(q,response,slice(0,3)),slope(q,response,slice(3,6)),
                    slope(q,response,between=True),slope(q,(hit+rival)*.5),slope(q,hit),slope(q,rival)))
    shifts=q@coefs.T
    pos=hit[:,:,None]-shifts[:,:,4:]
    neg=rival[:,:,None]-shifts[:,:,4:]
    center=.5*(pos.mean((0,1))+neg.mean((0,1)))
    scale=np.sqrt(.5*(pos.var((0,1))+neg.var((0,1)))+1.e-10)
    b=(t.sum(-1,keepdims=True)-t)/(n-2)
    absent,present,w=alt.paired_trials(b[...,None],p)
    # The first index of the pair is the physical probe identity, not the donor.
    u,_=alt.matching(n)
    same_shift=shifts[u[0]].reshape(-1,7)
    au=auxiliary(absent[:,0],same_shift)
    am=auxiliary(present[:,0],same_shift)
    cuts=np.array([alt.quantile(a,w) for a in au.T])
    spreads=np.sqrt(w@((au-w@au)**2)+1.e-10)
    stats.update(quality_coefficients=coefs.tolist(),aux_modes=AUX,
                 aux_false=(w@(au>=cuts)).tolist(),aux_recovery=(w@(am>=cuts)).tolist(),
                 aux_shift=(w@(am-au)).tolist())
    return np.r_[old,mu,coefs.ravel(),center,cuts,scale,spreads],stats,x,p


def calibrate(K,fields,features):
    rule,stats,_,_=fit_trials(K,fields,features)
    return rule,stats


class Model(previous.Model):
    modes=MODES

    def __init__(self,bank,fields,rule):
        require(rule.shape==(SIZE,) and np.isfinite(rule).all() and (rule[-3-len(AUX):]>0).all(),
                "Invalid packet quality calibration")
        super().__init__(bank,fields,rule[:previous.SIZE])
        self.rule=rule
        params=rule[previous.SIZE:]
        self.origin=params[:6]
        self.coefs=params[6:48].reshape(7,6)
        self.offset,self.unit=params[48:].reshape(2,-1)

    def margins(self,x,z):
        scores,_=self.fit.score(*self.inputs(x,z))
        direct=scores[:,:,[prev.MODES.index(k) for k in ("contrast","conditional")]]
        r=direct[:,:,1]
        t=(r-self.mu)*self.beta
        b=(t.sum(-1,keepdims=True)-t)/(t.shape[-1]-1)
        uniform=alt.sum_other(t)-np.log(t.shape[-1]-1)
        baseline=(np.stack((uniform,b),axis=2)-self.limits[:2])/self.spread[:2]
        q=quality(z)
        shifts=(q-self.origin)@self.coefs.T
        corrected=r[:,:,None]-shifts[:,None,4:]
        extras=auxiliary(b,shifts[:,None,:])
        norm=(np.concatenate((corrected,extras),axis=2)-self.offset)/self.unit
        checks=np.broadcast_to(q[:,None],(*r.shape,6))
        return np.concatenate(((direct-self.cut)/self.scale,norm[:,:,:3],baseline,norm[:,:,3:],checks),axis=2)

    def deployed(self,x,z,j):
        v=self.margins(x[None],z[None])[0,j]
        return v[MODES.index("adjusted")],v[MODES.index("residual")]


def update(previous_table,plane,z):
    require(z.shape==(*plane.shape,len(MODES)) and np.isfinite(z).all() and np.isfinite(plane).all(),
            "Invalid quality inputs")
    claim=plane[...,None]+np.tanh(.5*z[:,:,:len(CLAIMS)])
    rescue=np.maximum(claim[:,:,1:2],np.tanh(.5*z[:,:,len(CLAIMS):-len(CHECKS)]))
    adjusted=claim[:,:,2:3]
    extra=np.maximum(adjusted,np.tanh(.5*z[:,:,[MODES.index("residual"),MODES.index("mean_other")]]))
    local=np.concatenate((claim,rescue,extra),axis=2)
    locked=np.concatenate((plane[:,:,None],local),axis=2)
    if previous_table is not None:
        n=previous_table.shape[1]
        require(previous_table.shape==(len(z),n,len(ARMS)) and n<plane.shape[1],"Wrong history")
        cols=[ARMS.index("locked_"+name) for name in ("plane",*ROUTES)]
        locked[:,:n]=np.minimum(locked[:,:n],previous_table[:,:,cols])
    return np.concatenate((plane[:,:,None],locked[:,:,:1],z,local,locked[:,:,1:]),axis=2)


class Bank(alt.Bank):
    verifier="aligned_difficulty"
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
