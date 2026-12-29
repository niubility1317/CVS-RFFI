"""Condition identity evidence on residual directions that carry no estimated mean shift."""
import numpy as np
from scipy.special import logsumexp
from experiments.pamf_phase2_practical.io import require
from . import two_scatter_verifier as scatter,joint_history_verifier as history
from .association_verifier import WIDTH,AUX,INPUT,encode,measure,combine
from .frozen_registration import RegisteredBank,STAGES

VERSION="osr-packet-precision-c8-v1"
FIELDS=("null","active","ambient","all","span","full","peak")
METHODS=("null","paired","guarded","active","ambient","all","span","full","peak","named","later",
         "current","raw","raw_active","raw_ambient","raw_all")
PRIMARY="null"


def student(null,match,logdet,dim,nu):
    return .5*logdet+.5*(dim+nu)*(np.log1p(null/nu)[:,None]-np.log1p(match/nu))


def evaluate(model,x):
    center,basis,models,k=model
    P,M,lam,floor,unseen=models[0]
    a=x-center
    z=a@basis.T
    q=z@P
    outer=(np.sum(a*a,axis=1)-np.sum(z*z,axis=1)).clip(0.)/floor
    m=len(center)-len(basis)
    active=lam>0.
    q0=q[:,active]
    r,s,t=scatter.posterior(lam[active],k)
    mu=M[:,active]*r
    neg=(q0*q0/t).sum(1)
    pos=((q0*q0/s).sum(1)[:,None]-2.*((q0/s)@mu.T)+(mu*mu/s).sum(1)).clip(0.)
    logdet=np.log(t/s).sum()
    noise=(q[:,~active]**2).sum(1)
    dof=k-1.
    def marginal(h):
        return logsumexp(h,axis=1)-np.log(h.shape[1])
    # Condition the Gamma precision on equal-distribution coordinates, then compare names.
    def conditioned(energy,dim):
        return student(neg+energy,pos+energy[:,None],logdet,dim,dof)
    named=conditioned(noise,len(basis))
    active_only=conditioned(np.zeros_like(neg),int(active.sum()))
    combined=conditioned(noise+outer,len(center))
    _,vs,vt=scatter.posterior(unseen,k)
    all_axes=student(neg+noise+outer/vt,pos+(noise+outer/vs)[:,None],
                     logdet+m*np.log(vt/vs),len(center),dof)
    span=.5*(logdet+neg[:,None]-pos)
    whole=span+.5*(m*np.log(vt/vs)+(1./vt-1./vs)*outer[:,None])
    table=np.column_stack([marginal(v) for v in (named,active_only,combined,all_axes,span,whole)]
                          +[named.max(1)])
    precision=np.column_stack(((dof+np.count_nonzero(~active))/(dof+noise),
                               (dof+len(center)-active.sum())/(dof+noise+outer)))
    return table,named,precision


def calibrate(values,error):
    base,info=history.calibrate(values,error)
    states,rows=[],[]
    for n in STAGES:
        if n>len(values):
            break
        v=scatter.native(values[:n])
        pos,neg,qp,qn=[],[],[],[]
        for j in range(5):
            reduced=np.delete(v,j,axis=1)
            for i in range(n):
                mask=np.arange(n)!=i
                u,_,prec=evaluate(scatter.fit(reduced[mask])[0],v[:,j])
                pos.append(u[mask])
                neg.append(u[i])
                qp.append(prec[mask])
                qn.append(prec[i])
        a,b=np.concatenate(pos),np.stack(neg)
        center=.5*(a.mean(0)+b.mean(0))
        scale=(a.mean(0)-b.mean(0))/(.5*(a.var(0)+b.var(0))).clip(1.e-10)
        require(np.isfinite(scale).all(),"Nonfinite predictive calibration")
        model,detail=scatter.fit(v)
        states.append((n,model,center,scale))
        rows.append(dict(n=n,active=detail["active"],rank=detail["rank"],
                         known=a.mean(0).tolist(),foreign=b.mean(0).tolist(),slope=scale.tolist(),
                         pos_precision=np.median(np.concatenate(qp),axis=0).tolist(),
                         neg_precision=np.median(np.stack(qn),axis=0).tolist()))
    return (base,states),dict(precision=rows,**info)


def scores(model,x,e):
    base,states=model
    prior=history.scores(base,x,e)
    a=prior[:,:,history.METHODS.index("paired")]
    b=prior[:,:,history.METHODS.index("guarded")]
    extra=np.empty((*a.shape,8))
    start=0
    v=scatter.native(x)
    for n,state,mean,w in states:
        values,named,_=evaluate(state,v)
        current=(values-mean)*w
        extra[:,start:n,:7]=current[:,None]
        extra[:,start:n,7]=(named[:,start:n]-mean[-1])*w[-1]
        start=n
    u,active,ambient,whole,span,full,peak,who=np.moveaxis(extra,2,0)
    return np.stack((a+u,a,b,a+active,a+ambient,a+whole,a+span,a+full,a+peak,a+who,
                     a+u*(np.arange(n)>=6),a+current[:,:1],u,active,ambient,whole),axis=2)


class Bank(RegisteredBank):
    version,methods,primary=VERSION,METHODS,PRIMARY
    input_shape,width,aux=INPUT,WIDTH,AUX
    measure=staticmethod(measure)
    calibrate=staticmethod(calibrate)
    scores=staticmethod(scores)
    combine=staticmethod(combine)
