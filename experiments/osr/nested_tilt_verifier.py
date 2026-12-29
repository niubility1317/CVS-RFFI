"""Cross-fit the null for the complete response pattern with an outer device and packet deletion."""
import numpy as np
from scipy.optimize import minimize,brentq
from scipy.special import logsumexp,softmax
from experiments.pamf_phase2_practical.io import require
from . import roster_signature_verifier as pattern, projected_roster_verifier as direction
from . import set_logistic_verifier as trial,joint_history_verifier as history
from .association_verifier import WIDTH,AUX,INPUT,encode,measure,combine
from .frozen_registration import RegisteredBank,STAGES

VERSION="osr-nested-null-tilt-c8-v2"
METHODS=("tilted","paired","guarded","original","recenter","linear","sparse","isotropic",
         "veto","admit","latest","initial","raw","raw_original","raw_sparse","raw_iso")
PRIMARY="tilted"
FIELDS=("pattern","sparse","isotropic")


def bracket_shift(c,valid,d,n):
    """The derivative is nonnegative above the largest quadrature radius (including the ridge)."""
    radius,lw=direction.radial(d)
    term=radius*c[:,None]
    def derivative(delta):
        expected=(softmax(lw+delta*term,axis=1)*term).sum(1)
        return delta/n-np.mean(valid*(expected-delta))
    if derivative(0.)>=0.:
        return 0.
    return float(brentq(derivative,0.,float(radius[-1]),xtol=1.e-12))


def inner(values,error):
    n,k=values.shape[:2]
    rows=[]
    for j in range(k):
        ref=trial.reference(np.delete(values,j,axis=1),np.delete(error,j,axis=1))
        rows.append(trial.comparisons(ref,values[:,j],error[:,j]))
    t=np.concatenate(rows)
    y=np.tile(np.arange(n),k)
    if k==5:
        head,_=trial.learn(t,y)
        z=direction.logits(t,head)[:,:,1]
        return trial.reference(values,error),head,pattern.fit(z,y)[0],direction.estimate(z,y)
    # The same binary warm start and gallery objective as R223, no additional control heads.
    mu,sd=t.mean((0,1)),t.std((0,1)).clip(1.e-6)
    v=np.concatenate(((t-mu)/sd,np.ones((*t.shape[:2],1))),axis=2)
    w=np.zeros(v.shape[2])
    for mode in ("binary","set"):
        fit=minimize(trial.value_gradient,w,jac=True,args=(v,y,mode,1./n),method="L-BFGS-B",
                     options=dict(maxiter=160,ftol=1.e-11,gtol=1.e-7))
        require(fit.success and np.isfinite(fit.x).all(),"Failed inner gallery model")
        w=fit.x
    z=v@w
    c,valid=direction.positions(z)
    delta=bracket_shift(c[np.arange(len(y)),y],valid[:,0],n-1,n)
    return trial.reference(values,error),(mu,sd,w),pattern.fit(z,y,solver=bracket_shift)[0],delta


def readout(state,x,e):
    ref,(mu,sd,w),templates,delta=state
    t=trial.comparisons(ref,x,e)
    z=direction.logits(t,(mu,sd,w))[:,:,1] if w.ndim==2 else ((t-mu)/sd)@w[:-1]+w[-1]
    mix,_=pattern.project(templates,z)
    return np.column_stack((mix[:,:2],direction.score(z,delta)[0]))


def nested(v,e):
    n=len(v)
    inside,outside=[],[]
    for j in range(5):
        a,r=np.delete(v,j,axis=1),np.delete(e,j,axis=1)
        for i in range(n):
            keep=np.arange(n)!=i
            model=inner(a[keep],r[keep])
            probe=readout(model,v[:,j],e[:,j])
            inside.append(probe[keep])
            outside.append(probe[i])
    return np.concatenate(inside),np.stack(outside)


def calibrator(p,q,n):
    a,b=p.mean(0),q.mean(0)
    var=(.5*(p.var(0)+q.var(0))).clip(1.e-10)
    sd=np.sqrt(var)
    u=(q-b)/sd
    target=(a-b)/sd
    def objective(w):
        r=u*w
        value=logsumexp(r,axis=0)-np.log(len(q))-target*w+.5*w**2/n
        grad=(softmax(r,axis=0)*u).sum(0)-target+w/n
        return value.sum(),grad
    fit=minimize(objective,np.zeros(len(a)),method="L-BFGS-B",jac=True,
                 bounds=[(0.,None)]*len(a),options=dict(ftol=1.e-12,gtol=1.e-8))
    require(fit.success and np.isfinite(fit.x).all(),"Invalid density tilt")
    slope=fit.x/sd
    shift=logsumexp(q*slope,axis=0)-np.log(len(q))
    plain=logsumexp(q,axis=0)-np.log(len(q))
    norm=np.exp(q*slope-shift).mean(0)
    return (slope,shift,plain,.5*(a+b),(a-b)/var),dict(positive=a.tolist(),negative=b.tolist(),
           scale=sd.tolist(),slope=slope.tolist(),normalizer=shift.tolist(),initial=plain.tolist(),
           normalized=norm.tolist(),positive_fit=(slope*a-shift).tolist(),outer=len(q))


def calibrate(values,error):
    base,info=history.calibrate(values,error)
    stages,logs=[],[]
    for n in STAGES:
        if n>len(values):
            break
        x,e=values[:n],error[:n]
        before=None
        if stages:
            start,prior,(a,b,*_)=stages[-1]
            z=readout(prior,x[start:].reshape(-1,WIDTH),e[start:].reshape(-1,AUX))
            before=dict(count=len(z),plain=(z>=0).mean(0).tolist(),tilted=(a*z-b>=0).mean(0).tolist())
        head,stats=calibrator(*nested(x,e),n)
        stages.append((n,inner(x,e),head))
        logs.append(dict(n=n,previous=before,**stats))
    return (base,stages),dict(nested=logs,**info)


def scores(model,x,e):
    base,stages=model
    prior=history.scores(base,x,e)
    a=prior[:,:,history.METHODS.index("paired")]
    b=prior[:,:,history.METHODS.index("guarded")]
    extra=np.empty((*a.shape,6))
    start=0
    for n,state,(slope,shift,plain,mid,w) in stages:
        t=readout(state,x,e)
        q=t*slope-shift
        extra[:,start:n]=np.column_stack((q,t[:,0],t[:,0]-plain[0],(t[:,0]-mid[0])*w[0]))[:,None]
        start=n
    z,s,i,u,c,d=np.moveaxis(extra,2,0)
    return np.stack((a+z,a,b,a+u,a+c,a+d,a+s,a+i,a+np.minimum(z,0.),a+np.maximum(z,0.),
                     a+q[:,:1],a+z*(np.arange(n)<6),z,u,s,i),axis=2)


class Bank(RegisteredBank):
    version,methods,primary=VERSION,METHODS,PRIMARY
    input_shape,width,aux=INPUT,WIDTH,AUX
    measure=staticmethod(measure)
    calibrate=staticmethod(calibrate)
    scores=staticmethod(scores)
    combine=staticmethod(combine)
