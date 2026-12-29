"""Use pre-enrollment forecasts for new support, with a matched leave-slot evaluation of old devices."""
import numpy as np
from scipy.special import logsumexp,softmax,log_expit
from . import set_logistic_verifier as trial,projected_roster_verifier as projected
from . import joint_history_verifier as history
from .association_verifier import WIDTH,AUX,INPUT,encode,measure,combine
from .frozen_registration import RegisteredBank

VERSION="osr-prequential-experts-c8-v1"
FIELDS=("direction","absolute","binary_angle","binary","neutral")
METHODS=("balanced","paired","guarded","direction","absolute","uniform","negatives","positive",
         "exact","logit","current","later","raw","raw_direction","raw_absolute","raw_uniform")
PRIMARY="balanced"


def learn(v,e):
    n,k=v.shape[:2]
    points=[]
    for j in range(k):
        ref=trial.reference(np.delete(v,j,axis=1),np.delete(e,j,axis=1))
        points.append(trial.comparisons(ref,v[:,j],e[:,j]))
    t=np.concatenate(points)
    y=np.tile(np.arange(n),k)
    head,_=trial.learn(t,y)
    scores=projected.logits(t,head)
    delta=tuple(projected.estimate(scores[:,:,i],y) for i in (0,1))
    return n,trial.reference(v,e),head,delta


def forecast(state,x,e):
    n,ref,head,deltas=state
    z=projected.logits(trial.comparisons(ref,x,e),head)
    absolute=logsumexp(z,axis=1)-np.log(n)
    angular=[projected.score(z[:,:,i],deltas[i])[0] for i in (0,1)]
    return np.column_stack((angular[1],absolute[:,1],angular[0],absolute[:,0],np.zeros(len(x))))


def matched(v,e,old):
    # Outer probes and future names never enter the gallery statistics or any inner fit.
    a,b=[],[]
    for j in range(5):
        model=learn(np.delete(v[:old],j,axis=1),np.delete(e[:old],j,axis=1))
        score=forecast(model,v[:,j],e[:,j])
        a.append(score[:old])
        b.append(score[old:])
    return np.concatenate(a),np.concatenate(b)


def mixture(z,weights):
    logw=np.log(weights.clip(1.e-300))
    def mass(x):
        return logsumexp(log_expit(x)[:,None,:]+logw[None,:,:],axis=2)
    return mass(z)-mass(-z)


def update(risk,pos,neg,arrival,count):
    a=-log_expit(pos).mean(0)
    b=-log_expit(-neg).mean(0)
    c=-log_expit(-arrival).mean(0)
    cost=np.stack((.5*(a+b),b,a,.5*(a+c),np.zeros_like(a)))
    return risk+count*cost,np.stack((a,b,c))


def calibrate(values,error):
    (base,states),info=projected.calibrate(values,error)
    risk=np.zeros((5,len(FIELDS)))
    records,models=[],[]
    for ref in states:
        n=ref[0]
        prior=softmax(-risk,axis=1)
        if models:
            old,previous,weights=models[-1]
            arrival=forecast(previous,values[old:n].reshape(-1,WIDTH),error[old:n].reshape(-1,AUX))
            pos,neg=matched(values[:n],error[:n],old)
            risk,losses=update(risk,pos,neg,arrival,n-old)
            forecasted=mixture(arrival,weights)
            records.append(dict(old=old,n=n,count=len(arrival),prior=prior[0].tolist(),
                       weights=softmax(-risk,axis=1)[0].tolist(),loss=losses.tolist(),
                       forecast=(-log_expit(-forecasted).mean(0)).tolist(),
                       positive=(forecasted>=0.).mean(0).tolist(),
                       incoming=(arrival>=0.).mean(0).tolist()))
        models.append((n,ref,softmax(-risk,axis=1)))
    return (base,models),dict(prequential=records,**info)


def scores(model,x,e):
    base,states=model
    prior=history.scores(base,x,e)
    a=prior[:,:,history.METHODS.index("paired")]
    b=prior[:,:,history.METHODS.index("guarded")]
    extra=np.empty((*a.shape,8))
    start=0
    for n,ref,weights in states:
        z=forecast(ref,x,e)
        t=mixture(z,weights)
        extra[:,start:n,:5]=t[:,None,:]
        extra[:,start:n,5:7]=z[:,None,:2]
        extra[:,start:n,7]=(z@weights[0])[:,None]
        start=n
    u,out,p,exact,avg,direct,absolute,logit=np.moveaxis(extra,2,0)
    return np.stack((a+u,a,b,a+direct,a+absolute,a+avg,a+out,a+p,a+exact,
                     a+logit,a+t[:,:1],a+u*(np.arange(n)>=6),u,direct,absolute,avg),axis=2)


class Bank(RegisteredBank):
    version,methods,primary=VERSION,METHODS,PRIMARY
    input_shape,width,aux=INPUT,WIDTH,AUX
    measure=staticmethod(measure)
    calibrate=staticmethod(calibrate)
    scores=staticmethod(scores)
    combine=staticmethod(combine)
