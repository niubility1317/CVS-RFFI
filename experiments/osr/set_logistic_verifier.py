"""Fit membership directly on paired galleries, keeping the deployed name outside the classifier."""
import numpy as np
from scipy.special import expit,logsumexp
from scipy.optimize import minimize
from experiments.pamf_phase2_practical.io import require
from . import joint_history_verifier as history
from .association_verifier import NATIVE,WIDTH,AUX,INPUT,encode,measure,combine,unit
from .frozen_registration import RegisteredBank,STAGES

VERSION="osr-conditional-gallery-logit-c8-v1"
METHODS=("set","paired","guarded","binary","plain","cold","peak","selected","veto","admit",
         "current","initial","raw","raw_binary","raw_plain","raw_selected")
PRIMARY="set"


def reference(v,e):
    n,k=v.shape[:2]
    views=v[:,:,:NATIVE].reshape(n,k,8,320)
    a=views.mean(1)
    variance=np.square(views-a[:,None]).sum((1,3))/(k-1.)
    return unit(a),variance,v[:,:,-1],e[:,:,0]


def comparisons(state,x,e):
    c,v,f,r=state
    q=unit(x[:,:NATIVE].reshape(len(x),8,320))
    dist=(1.-np.einsum("bwd,nwd->bnw",q,c,optimize=True)).clip(1.e-10)
    shape=np.broadcast_to(np.log(v.clip(1.e-10)),dist.shape)
    # The proposal features of one name never depend on other members of the synthetic gallery.
    delta=x[:,-1,None]-f.mean(1)
    noise=(e[:,0,None]+np.maximum(f.var(1,ddof=1),r.mean(1))*(1.+1./f.shape[1])).clip(1.e-12)
    frequency=-np.log1p(delta**2/noise)
    return np.concatenate((-np.log(dist),shape,frequency[:,:,None],np.log(noise)[:,:,None]),axis=2)


def trials(values,error):
    n=len(values)
    rows=[]
    for j in range(5):
        ref=reference(np.delete(values,j,axis=1),np.delete(error,j,axis=1))
        rows.append(comparisons(ref,values[:,j],error[:,j]))
    return np.concatenate(rows),np.tile(np.arange(n),5)


def value_gradient(theta,v,y,mode,penalty):
    # v [probes,names,features] includes its intercept column; y identifies the held probe.
    z=v@theta
    n=z.shape[1]
    keep=np.arange(n)[None,:]!=y[:,None]
    def loss(a,t):
        return np.logaddexp(0.,(1.-2.*t)*a)
    if mode=="binary":
        weight=np.where(keep,1./(n-1.),1.)
        target=(~keep).astype(float)
        cost=(weight*loss(z,target)).sum()
        grad=weight*(expit(z)-target)
    elif mode=="set":
        # For each probe, remove one complete name. It is outside iff its own name was removed.
        omitted=np.where(np.eye(n,dtype=bool)[None],-np.inf,z[:,None,:])
        logmass=logsumexp(omitted,axis=2)
        logit=logmass-np.log(n-1.)
        target=keep.astype(float)
        weight=np.where(keep,1./(n-1.),1.)
        cost=(weight*loss(logit,target)).sum()
        d=weight*(expit(logit)-target)
        grad=np.einsum("bk,bki->bi",d,np.exp(omitted-logmass[:,:,None]))
    else:
        raise ValueError("Unknown supervision")
    reg=theta.copy()
    reg[-1]=0.
    scale=.5/len(z)
    return cost*scale+.5*penalty*(reg@reg),np.einsum("bi,bid->d",grad,v)*scale+penalty*reg


def learn(t,y):
    n=t.shape[1]
    mu=t.mean((0,1))
    sd=t.std((0,1)).clip(1.e-6)
    v=np.concatenate(((t-mu)/sd,np.ones((*t.shape[:2],1))),axis=2)
    zero=np.zeros(v.shape[2])
    fitted,logs=[],[]
    for mode,init,ids in (("binary",None,np.arange(19)),("set",0,np.arange(19)),
                          ("set",None,np.r_[:8,18]),("set",None,np.arange(19))):
        start=zero if init is None else fitted[init]
        z=minimize(value_gradient,start[ids],jac=True,args=(v[:,:,ids],y,mode,1./n),
                   method="L-BFGS-B",options=dict(maxiter=160,ftol=1.e-11,gtol=1.e-7))
        require(z.success and np.isfinite(z.x).all(),"Invalid gallery logistic fit: "+str(z.message))
        theta=zero.copy()
        theta[ids]=z.x
        fitted.append(theta)
        loss=[float(value_gradient(theta,v,y,role,0.)[0]) for role in ("binary","set")]
        logs.append(dict(iterations=int(z.nit),loss=loss,objective=float(z.fun),
                         scale=float(np.linalg.norm(theta[:-1])),bias=float(theta[-1]),weights=theta[:-1].tolist()))
    return (mu,sd,np.stack(fitted,axis=1)),logs


def calibrate(values,error):
    base,info=history.calibrate(values,error)
    states,logs=[],[]
    for n in STAGES:
        if n>len(values):
            break
        x,e=values[:n],error[:n]
        head,training=learn(*trials(x,e))
        states.append((n,reference(x,e),head))
        logs.append(dict(n=n,training=training))
    return (base,states),dict(objectives=logs,**info)


def readout(state,head,x,e):
    t=comparisons(state,x,e)
    mu,sd,w=head
    z=((t-mu)/sd)@w[:-1]+w[-1]
    score=logsumexp(z,axis=1)-np.log(z.shape[1])
    return np.column_stack((score,z[:,:,1].max(1))),z[:,:,1]


def scores(model,x,e):
    base,states=model
    old=history.scores(base,x,e)
    stable=old[:,:,history.METHODS.index("paired")]
    guard=old[:,:,history.METHODS.index("guarded")]
    collected=np.empty((*stable.shape,6))
    start=0
    for n,ref,head in states:
        mix,named=readout(ref,head,x,e)
        collected[:,start:n,:5]=mix[:,None,:]
        collected[:,start:n,5]=named[:,start:n]
        start=n
    b,s,p,c,k,j=np.moveaxis(collected,2,0)
    return np.stack((stable+s,stable,guard,stable+b,stable+p,stable+c,stable+k,stable+j,
                     stable+np.minimum(s,0.),stable+np.maximum(s,0.),stable+mix[:,1:2],
                     stable+s*(np.arange(n)<6),s,b,p,j),axis=2)


class Bank(RegisteredBank):
    version,methods,primary=VERSION,METHODS,PRIMARY
    input_shape,width,aux=INPUT,WIDTH,AUX
    measure=staticmethod(measure)
    calibrate=staticmethod(calibrate)
    scores=staticmethod(scores)
    combine=staticmethod(combine)
