"""Use only the six original device hypotheses for a phase-orbit check of early admissions."""
import numpy as np
from scipy.special import logsumexp,log_softmax
from experiments.pamf_phase2_practical.io import require
from . import association_verifier as observed,protected_cohort_verifier as guard
from .frozen_registration import RegisteredBank

VERSION="osr-original-head-c8-f0-crop24-v1"
INPUT=(observed.INPUT[0]+48,)
WIDTH,AUX=observed.WIDTH+48,observed.AUX
FIELDS=("consensus","energy","centered","peak","gap","posterior","entropy","agreement","worst","single")
METHODS=("consensus","guarded",*FIELDS[1:],"soft","strict","veto")
PRIMARY="consensus"


def encode(reader,iq,device,batch):
    from experiments.pamf_phase2_practical import phase_orbit as orbit
    from .gallery import views
    require(iq.ndim==3 and iq.shape[1:]==(2,256) and np.isfinite(iq).all(),"Need aligned IQ")
    f,z=orbit.extract(reader,iq,device,batch=batch,aggregate=orbit.ensemble_moments,phase_eighths=True,
                        fast_transfer=True,return_phase_logits=True,all_phase_logits=True)
    require(z.shape==(len(iq),8,6) and np.isfinite(z).all(),"Expected an intact six-class C8 readout")
    native=views(f,f)[:,:8].reshape(len(iq),observed.NATIVE)
    return np.column_stack((native,iq.reshape(-1,512),z.reshape(-1,48)))


def measure(iq):
    require(iq.ndim==2 and iq.shape[1:]==INPUT and np.isfinite(iq).all(),"Bad original-head observation")
    x,e=observed.measure(iq[:,:-48])
    return np.column_stack((x,iq[:,-48:])),e


def statistics(z):
    h=z.mean(1)
    logp=log_softmax(z,axis=2)
    log_bar=logsumexp(logp,axis=1)-np.log(8.)
    score=logp.mean(1).max(1)
    energy=logsumexp(h,axis=1)-np.log(6.)
    entropy=(np.exp(log_bar)*log_bar).sum(1)
    mean_entropy=(np.exp(logp)*logp).sum(2).mean(1)
    top=np.sort(h,axis=1)
    # Negative Jensen-Shannon divergence is large when phase views agree.
    return np.column_stack((score,energy,energy-h.mean(1),top[:,-1],top[:,-1]-top[:,-2],
              log_bar.max(1),entropy,entropy-mean_entropy,logp.min(1).max(1),logp[:,0].max(1)))


def calibrate(values,error):
    states,info=guard.calibrate(values[:,:,:-48],error)
    t=statistics(values[:6,:,-48:].reshape(-1,8,6))
    ref=np.sort(t,axis=0)
    info.update(fields=FIELDS,center=t.mean(0).tolist(),sd=t.std(0).tolist(),
                min_support=ref[0].tolist(),threshold=ref[2].tolist())
    return (states,ref),info


def ranks(ref,t):
    return (1.+np.column_stack([np.searchsorted(ref[:,i],t[:,i],side="right")
                               for i in range(t.shape[1])]))/(len(ref)+1.)


def scores(model,x,e):
    states,ref=model
    g=guard.scores(states,x[:,:-48],e)[:,:,0]
    p=ranks(ref,statistics(x[:,-48:].reshape(-1,8,6)))
    cap=np.log(p/.1)
    u=cap[:,0,None]
    cols=(u,g,*(c[:,None] for c in cap.T[1:]),g+np.minimum(0.,u),np.log(p[:,:1]/.02),u)
    return np.stack(np.broadcast_arrays(*cols),axis=2)


def decision(margin,raw,original):
    g=observed.combine(margin,raw[...,1])
    result=np.minimum(g[...,None],raw)
    result[...,1]=g
    result[...,11]=observed.combine(margin,raw[...,11])
    result[...,13]=np.where(raw[...,0]<0.,np.minimum(g,raw[...,0]),g)
    return np.where(np.asarray(original)[...,None],result,g[...,None])


def fuse(control,measurement,keys,bases):
    first=np.arange(control.shape[1])<6
    return np.concatenate((control,measurement,*(decision(control[:,:,keys.index(k)],measurement,first)
                           for k in bases)),axis=2)


class Bank(RegisteredBank):
    version,methods,primary=VERSION,METHODS,PRIMARY
    input_shape,width,aux=INPUT,WIDTH,AUX
    measure=staticmethod(measure)
    calibrate=staticmethod(calibrate)
    scores=staticmethod(scores)

    def verify(self,iq,name,margin,*,space,method=PRIMARY):
        require(space and space==self.space and name in self.names and method in METHODS
                and iq.shape==INPUT and np.isfinite(margin),"Wrong observation, rule or name")
        j=self.names.index(name)
        data=scores(self.model,*measure(iq[None]))[0,j]
        value=float(decision(margin,data,j<6)[METHODS.index(method)])
        return dict(candidate=name,accepted=value>=0,output=name if value>=0 else None,margin=value)
