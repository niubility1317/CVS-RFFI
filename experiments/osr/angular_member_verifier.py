"""Learn membership, not just identity, on directions of the comparison vector."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp,expit,hyp0f1
from experiments.pamf_phase2_practical.io import require
from . import set_logistic_verifier as trial,projected_roster_verifier as projected
from . import joint_history_verifier as history
from .association_verifier import WIDTH,AUX,INPUT,encode,measure,combine
from .frozen_registration import RegisteredBank

VERSION="osr-angular-membership-c8-v1"
METHODS=("joint","paired","guarded","fixed","label","direction","named","peak","current",
         "veto","admit","initial","raw","raw_fixed","raw_label","raw_old")
PRIMARY="joint"


def partition(tau,k):
    # E[exp(kappa <U,v>)] for U uniform on the unit sphere of a (k-1)-dimensional subspace.
    d=k-1.
    x=tau*tau*d/4.
    f=hyp0f1(.5*d,x)
    return np.log(f),tau*hyp0f1(.5*d+1.,x)/f


def pool(z,tau):
    k=z.shape[1]
    c,valid=projected.positions(z)
    named=(tau*np.sqrt(k-1.)*c-partition(tau,k)[0])*valid
    return logsumexp(named,axis=1)-np.log(k),named


def angular_loss(par,features,y,anchor,task,reg):
    z=features@par[:-1]
    b,n=z.shape
    tau=par[-1]
    if task=="label":
        masks=np.ones((1,n),dtype=bool)
        k=n
    elif task=="member":
        masks=~np.eye(n,dtype=bool)
        k=n-1
    else:
        raise ValueError("Unexpected task")
    centered=(z[:,None,:]-(z@masks.T)[:,:,None]/k)*masks
    radius=np.linalg.norm(centered,axis=2,keepdims=True)
    active=radius[:,:,0]>1.e-12
    radius=np.where(active[:,:,None],radius,1.)
    u=np.where(active[:,:,None],centered/radius,0.)
    h=u*np.sqrt(k)
    # kappa=tau*sqrt(k-1), and the projected name axes have length sqrt(1-1/k).
    logits=np.where(masks,tau*h,-np.inf)
    logmass=logsumexp(logits,axis=2)
    probs=np.exp(logits-logmass[:,:,None])
    if task=="label":
        losses=logmass[:,0]-logits[np.arange(b),0,y]
        g=probs/b
        g[np.arange(b),0,y]-=1./b
        cost=losses.mean()
        dt=0.
    else:
        normal,dnormal=partition(tau,k)
        odds=(logmass-np.log(k)-normal)*active
        target=np.arange(n)[None,:]!=y[:,None]
        weights=np.where(target,1./k,1.)/(2.*b)
        cost=(weights*np.logaddexp(0.,(1.-2.*target)*odds)).sum()
        derivative=weights*(expit(odds)-target)*active
        g=derivative[:,:,None]*probs
        dt=-derivative.sum()*dnormal
    dt+=(g*h).sum()
    du=g*(tau*np.sqrt(k))*active[:,:,None]
    dz=(du-u*(du*u).sum(2,keepdims=True))/radius
    dz=(dz-dz.sum(2,keepdims=True)/k)*masks
    gradient=np.r_[np.einsum("bi,bid->d",dz.sum(1),features),dt]
    step=par-anchor
    return cost+.5*reg*(step@step),gradient+reg*step


def learn(t,y,head,delta):
    mu,sd,w=head
    v=(t-mu)/sd
    n=v.shape[1]
    # Fix the projection along the reference axis. A ratio of norms otherwise lets w approach zero.
    reference=w[:-1,1]
    axis=reference/max(np.linalg.norm(reference),1.e-12)
    anchor=np.r_[axis,delta]
    tangent=np.eye(len(anchor))
    tangent[:-1,:-1]-=np.outer(axis,axis)
    free=np.arange(len(anchor))
    heads,logs=[],[]
    for mode,ids in (("member",free),("member",free[-1:]),("label",free)):
        def materialize(u):
            return anchor+tangent[:,ids]@(u-anchor[ids])
        def objective(u):
            par=materialize(u)
            val,g=angular_loss(par,v,y,anchor,mode,1./n)
            return val,tangent[:,ids].T@g
        result=minimize(objective,anchor[ids],jac=True,method="L-BFGS-B",
                        bounds=[(None,None)]*(len(ids)-1)+[(0.,np.sqrt(n-1.))],
                        options=dict(ftol=1.e-10,gtol=1.e-7,maxiter=200,maxls=50))
        require(result.success and np.isfinite(result.x).all(),"Angular objective: "+str(result.message))
        par=materialize(result.x)
        heads.append(par)
        logs.append(dict(tau=float(par[-1]),steps=int(result.nit),drift=float(np.linalg.norm(par[:-1]-anchor[:-1])),
                         member=float(angular_loss(par,v,y,anchor,"member",0.)[0]),
                         label=float(angular_loss(par,v,y,anchor,"label",0.)[0])))
    return np.stack(heads,axis=1),logs


def calibrate(values,error):
    (base,states),stat=projected.calibrate(values,error)
    heads,logs=[],[]
    for n,ref,head,deltas in states:
        t,y=trial.trials(values[:n],error[:n])
        params,row=learn(t,y,head,deltas[1])
        heads.append((n,ref,head,deltas[1],params))
        logs.append(dict(n=n,training=row))
    return (base,heads),dict(angular=logs,**stat)


def scores(model,x,e):
    base,states=model
    prior=history.scores(base,x,e)
    a=prior[:,:,history.METHODS.index("paired")]
    b=prior[:,:,history.METHODS.index("guarded")]
    extra=np.empty((*a.shape,6))
    start=0
    for n,ref,head,delta,pars in states:
        t=trial.comparisons(ref,x,e)
        z=((t-head[0])/head[1])@pars[:-1]
        for j in range(3):
            p,named=pool(z[:,:,j],pars[-1,j])
            extra[:,start:n,j]=p[:,None]
            if j==0:
                now=p[:,None]
                extra[:,start:n,4]=named[:,start:n]
                extra[:,start:n,5]=named.max(1,keepdims=True)
        old=projected.score(projected.logits(t,head)[:,:,1],delta)[0]
        extra[:,start:n,3]=old[:,None]
        start=n
    current,fixed,label,original,who,peak=np.moveaxis(extra,2,0)
    return np.stack((a+current,a,b,a+fixed,a+label,a+original,a+who,a+peak,a+now,
                     a+np.minimum(current,0.),a+np.maximum(current,0.),a+current*(np.arange(n)<6),
                     current,fixed,label,original),axis=2)


class Bank(RegisteredBank):
    version,methods,primary=VERSION,METHODS,PRIMARY
    input_shape,width,aux=INPUT,WIDTH,AUX
    measure=staticmethod(measure)
    calibrate=staticmethod(calibrate)
    scores=staticmethod(scores)
    combine=staticmethod(combine)
