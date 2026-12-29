"""Test how carrier ambiguity and predictive uncertainty affect one proposed identity."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp,softmax,stdtr
from experiments.pamf_phase2_practical.io import require
from . import oscillator_verifier as clock
from .oscillator_verifier import measure,combine

VERSION="osr-carrier-competition-v1"
METHODS=("bounded","predictive","conflict","credit","relative","occupancy","intersection","tail",
         "fixed","fixed_discount","old","old_conflict","old_discount","normal")
PRIMARY="bounded"


def held(x,e,params):
    """Predict each enrollment shot using the other four in the same identity."""
    r=params[0]+params[1]*e
    p=1./r
    n,k=x.shape
    mask=1.-np.eye(k)
    prec=p@mask
    pred=((p*x)@mask)/prec
    return x-pred,r+1./prec


def loss(v,x,e):
    # t4 log density with variance R and scale^2=R/2; prior has one device's scale.
    d,r=held(x,e,np.exp(v))
    return float(.5*(v@v)/len(x)+np.mean(.5*np.log(r)+2.5*np.log1p(.5*d*d/r)))


def fit_noise(x,e):
    # Units are empirical pooled shot variance, not the variance of held-out queries.
    within=max(float(np.var(x,axis=1,ddof=1).mean()),1.e-8)
    a=(x-x.mean())/np.sqrt(within)
    b=e/within
    opt=minimize(loss,np.zeros(2),args=(a,b),method="L-BFGS-B",bounds=[(-10.,10.)]*2)
    require(opt.success and np.isfinite(opt.fun),"Carrier calibration did not converge")
    noise=np.exp(opt.x)*np.array([within,1.])
    return noise,within,dict(before=loss(np.zeros(2),a,b),after=float(opt.fun),
                              empirical=within,floor=float(noise[0]),multiplier=float(noise[1]))


def posterior(x,e,noise):
    v=noise[0]+noise[1]*e
    p=1./v
    variance=1./p.sum(1)
    centers=(p*x).sum(1)*variance
    mean=centers.mean()
    between=max(0.,float(centers.var(ddof=1)-variance.mean()))
    gain=between/(between+variance)
    return mean,between,mean+gain*(centers-mean),gain*variance,noise


def calibrate(values,error):
    x,e=values[:,:,0],error[:,:,0,0]
    noise,within,stats=fit_noise(x,e)
    live=posterior(x,e,noise)
    constant=posterior(x,e,np.array([within,0.]))
    parent,prior=clock.calibrate(values,error)
    rows=[]
    for tag,par in (("calibrated",noise),("fixed",constant[-1])):
        d,v=held(x,e,par)
        u=d/np.sqrt(v)
        rows.append(dict(method=tag,rmse=float(np.sqrt(np.mean(d*d))),
                     mean_square_normalized=float(np.mean(u*u)),median_abs=float(np.median(abs(u)))))
    return (live,constant,parent),dict(noise=stats,between=live[1],center=float(live[0]),
        posterior_center=live[2].tolist(),posterior_variance=live[3].tolist(),held=rows,original=prior)


def predictive(model,x,e):
    mean,between,centers,uncertainty,noise=model
    r=noise[0]+noise[1]*e
    u=r[:,None]+uncertainty[None]
    b=r+between
    a=(x[:,None]-centers[None])**2/u
    z=(x-mean)**2/b
    scale=.5*(np.log(b)[:,None]-np.log(u))
    t=scale+2.5*(np.log1p(z/2.)[:,None]-np.log1p(a/2.))
    normal=scale+.5*(z[:,None]-a)
    tail=2.*stdtr(4,-np.sqrt(2.*a))
    return t,normal,tail


def discount(t):
    return np.minimum(0.,t)+softmax(t,axis=1)*np.maximum(0.,t)


def scores(model,x,error):
    live,fixed,previous=model
    t,g,p=predictive(live,x[:,0],error[:,0,0])
    f=predictive(fixed,x[:,0],error[:,0,0])[0]
    old=clock.scores(previous,x,error)[:,:,0]
    total=logsumexp(t,axis=1,keepdims=True)-np.log(t.shape[1])
    relative=t-total
    values=(discount(t),t,np.minimum(0.,t),np.maximum(0.,t),relative,
            np.broadcast_to(total,t.shape),np.minimum(t,relative),
            np.minimum(0.,np.log(np.maximum(p,1.e-300)/.05)),f,discount(f),old,
            np.minimum(0.,old),discount(old),g)
    result=np.stack(values,axis=-1)
    require(np.isfinite(result).all(),"Invalid predictive evidence")
    return result


class Bank(clock.Bank):
    version=VERSION
    methods=METHODS
    fit=staticmethod(calibrate)
    predictions=staticmethod(scores)

    def verify(self,iq,name,margin,*,space,method=PRIMARY):
        return super().verify(iq,name,margin,space=space,method=method)
