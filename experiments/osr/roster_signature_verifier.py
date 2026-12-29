"""Infer membership from a transmitter's complete response across the enrolled roster."""
import numpy as np
from scipy.special import logsumexp,softmax
from scipy.optimize import minimize
from experiments.pamf_phase2_practical.io import require
from . import impostor_precision_verifier as background,projected_roster_verifier as direction
from . import set_logistic_verifier as trial,joint_history_verifier as history
from .association_verifier import WIDTH,AUX,INPUT,encode,measure,combine
from .frozen_registration import RegisteredBank

VERSION="osr-roster-signature-c8-v1"
METHODS=("pattern","paired","guarded","sparse","level","sparse_level","diagonal","sparse_diagonal",
         "isotropic","named","veto","current","raw","raw_sparse","raw_level","raw_iso")
PRIMARY="pattern"
FIELDS=("pattern","sparse","level","sparse_level","diagonal","sparse_diagonal")


def standardized(v,P):
    return np.sqrt(np.maximum(np.sum((v@P)*v,axis=-1),0.))


def cosines(z,mu,P,signatures):
    v=z-mu
    denominator=standardized(v,P)[:,None]*standardized(signatures,P)[None]
    c=np.divide(v@P@signatures.T,denominator,out=np.zeros_like(denominator),where=denominator>1.e-12)
    return c.clip(-1.,1.),denominator>1.e-12


def conditional_shift(c,valid,d,n):
    radius,weights=direction.radial(d)
    term=radius*c[:,None]
    def objective(parameter):
        a=parameter[0]
        angle=weights+term*a
        llr=logsumexp(angle,axis=1)-.5*a*a
        derivative=np.sum(softmax(angle,axis=1)*term,axis=1)-a
        return .5*a*a/n-np.mean(valid*llr),np.array([a/n-np.mean(valid*derivative)])
    result=minimize(objective,[0.],method="L-BFGS-B",jac=True,bounds=[(0.,None)],
                    options=dict(ftol=1.e-12,gtol=1.e-8))
    require(result.success and np.isfinite(result.x).all(),"Shift estimation failed")
    return float(result.x[0])


def fit(z,y,*,solver=conditional_shift):
    mu,cov=background.impostor(z,y)
    P,_=background.precision(cov)
    n=len(mu)
    signature=np.stack([z[y==j].mean(0)-mu for j in range(n)])
    # Delete the query support's own row from its entry in the response dictionary.
    count=np.bincount(y,minlength=n)[y,None]
    leave=(signature[y]*count-(z-mu))/(count-1.)
    heads,logs=[],[]
    for i,dense,offset in ((2,True,True),(2,False,True),(0,True,False),(0,False,False),
                           (3,True,True),(3,False,True)):
        precision=P[i]
        d=n-int(offset)
        template=signature if dense else np.eye(n)
        full,available=cosines(z,mu,precision,template)
        ix=np.arange(len(y)),y
        if dense:
            cross,good=cosines(z,mu,precision,leave)
            c,valid=cross.diagonal(),good.diagonal()
        else:
            c,valid=full[ix],available[ix]
        shift=solver(c,valid,d,n)
        heads.append((precision,template,d,shift))
        logs.append(dict(shift=shift,complete=float(full[ix].mean()),deleted=float(c.mean()),
                         active=int(valid.sum())))
    return (mu,heads),logs


def project(head,z):
    mu,fields=head
    mix=[]
    for P,basis,d,shift in fields:
        c,valid=cosines(z,mu,P,basis)
        scores=direction.evidence(c,d,shift)*valid
        if not mix:
            first=scores
        mix.append(logsumexp(scores,axis=1)-np.log(z.shape[1]))
    return np.column_stack(mix),first


def calibrate(values,error):
    (base,states),info=trial.calibrate(values,error)
    models,logs=[],[]
    for n,ref,head in states:
        t,y=trial.trials(values[:n],error[:n])
        z=direction.logits(t,head)[:,:,1]
        patterns,metrics=fit(z,y)
        scale=direction.estimate(z,y)
        models.append((n,ref,head,patterns,scale))
        logs.append(dict(n=n,fields=FIELDS,geometry=metrics,iso=scale))
    return (base,models),dict(pattern=logs,**info)


def scores(model,x,e):
    base,models=model
    old=history.scores(base,x,e)
    a=old[:,:,history.METHODS.index("paired")]
    b=old[:,:,history.METHODS.index("guarded")]
    extra=np.empty((*a.shape,8))
    start=0
    for n,ref,head,patterns,scale in models:
        z=direction.logits(trial.comparisons(ref,x,e),head)[:,:,1]
        mix,named=project(patterns,z)
        extra[:,start:n,:6]=mix[:,None]
        extra[:,start:n,6]=direction.score(z,scale)[0][:,None]
        extra[:,start:n,7]=named[:,start:n]
        start=n
    f,s,l,h,d,k,iso,j=np.moveaxis(extra,2,0)
    return np.stack((a+f,a,b,a+s,a+l,a+h,a+d,a+k,a+iso,a+j,a+np.minimum(f,0.),
                     a+mix[:,:1],f,s,l,iso),axis=2)


class Bank(RegisteredBank):
    version,methods,primary=VERSION,METHODS,PRIMARY
    input_shape,width,aux=INPUT,WIDTH,AUX
    measure=staticmethod(measure)
    calibrate=staticmethod(calibrate)
    scores=staticmethod(scores)
    combine=staticmethod(combine)
