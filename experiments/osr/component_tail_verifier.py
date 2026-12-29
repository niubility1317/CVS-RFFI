"""Tail calibration of an agreement statistic, using only earlier pre-enrollment comparisons."""
import numpy as np
from scipy.special import logsumexp,softmax
from experiments.pamf_phase2_practical.io import require
from . import component_agreement_verifier as original

VERSION="osr-empirical-agreement-tail-v1"
BIRTH=original.BIRTH
KEYS=original.KEYS
FIELDS=("student","mass","cosine","spread","candidate","plain","power")
RULES=FIELDS+("uncorrected","current","selected","positive","veto")
RAW=("tail_cal","tail_mass","tail_plain","tail_cosine")
WIDTH=5


def statistics(x):
    t=np.asarray(x,dtype=float)
    require(t.ndim==3 and t.shape[2]==len(KEYS) and t.shape[1] in BIRTH and np.isfinite(t).all(),
            "Invalid public component scores")
    n=t.shape[1]
    a=t[:,:,[0,2]]
    a-=a.mean(1,keepdims=True)
    p=softmax(a/a.std(1,keepdims=True).clip(1.e-10),axis=1)
    u,v=np.moveaxis(p,2,0)
    prod=n*u*v
    mass=prod.sum(1)
    x0,y0=u-1./n,v-1./n
    scale=n*np.linalg.norm(x0,axis=1)*np.linalg.norm(y0,axis=1)
    cosine=np.divide(mass-1.,scale,out=np.zeros_like(mass),where=scale>1.e-12).clip(-1.,1.)
    z=cosine*np.sqrt(n-1.)
    return np.column_stack((z,np.log(mass),cosine,scale,prod.max(1))),np.log(n*prod)


def evidence(observation):
    return statistics(observation)


def normalizer(episodes):
    if not episodes:
        return np.empty((0,WIDTH),float)
    ref=np.concatenate(episodes)
    require(ref.shape[1:]==(WIDTH,) and np.isfinite(ref).all(),"Invalid reference trials")
    return ref


def rank(x,ref):
    # All comparisons are against frozen enrollment rows. Ties increase the tail probability.
    return (1.+(ref[None]>=x[:,None]).sum(1))/(len(ref)+1.)


def calibrated(x,ref):
    if not len(ref):
        return np.zeros((len(x),len(FIELDS)))
    p=rank(x,ref)
    loge=-np.log(2.)-.5*np.log(p)
    plain=x[:,1]-(logsumexp(ref[:,1])-np.log(len(ref)))
    # A proper mixture over the powers (1-s) p^(-s), with a uniform mixing law.
    t=-np.log(p[:,0])
    mix=np.divide(np.expm1(t)-t,t*t,out=np.full_like(t,.5),where=t>1.e-8)
    return np.column_stack((loge,plain,np.log(mix)))


def describe(obs,prior):
    values=calibrated(obs,prior)
    return dict(count=len(obs),reference=len(prior),mean=obs.mean(0).tolist(),
                fraction=(values>0.).mean(0).tolist(),exp_mean=np.exp(values).mean(0).tolist())


def step(observation,bias,past=None):
    n=observation.shape[1]
    j=BIRTH.index(n)
    require(bias.shape==(5*(n-6),WIDTH) and
            ((j==0 and past is None) or (j>0 and past is not None and
             past.shape==(len(observation),BIRTH[j-1],len(FIELDS)+2))),"Wrong enrollment prefix")
    x,named=statistics(observation)
    z=calibrated(x,bias)
    old=BIRTH[j-1] if j else 0
    q=np.empty((len(x),n,len(FIELDS)+2))
    if j:
        q[:,:old]=past
    q[:,old:,:len(FIELDS)]=z[:,None,:]
    q[:,old:,-2]=x[:,1,None]
    q[:,old:,-1]=named[:,old:]
    return q,z[:,0,None]


def fuse(base,stage,current):
    scores=original.fuse(base,stage,current)
    scores[:,:,-4:]=stage[:,:,[0,1,5,2]]
    return scores


def verify_one(base,observation,bias,*,name,names,registered_at):
    require(registered_at in BIRTH and len(names)==registered_at and name in names
            and next(n for n in BIRTH if n>names.index(name))==registered_at
            and observation.shape==(len(names),len(KEYS)) and np.isfinite(base)
            and bias.shape==(5*(registered_at-6),WIDTH) and np.isfinite(bias).all(),
            "Incompatible birth roster")
    v=calibrated(statistics(observation[None])[0],bias)[0,0]
    margin=float(base+np.tanh(.5*v))
    return dict(candidate=name,accepted=margin>=0.,margin=margin,output=name if margin>=0. else None)
