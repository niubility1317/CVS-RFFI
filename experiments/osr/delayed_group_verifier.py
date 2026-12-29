"""Revise a batch once, after its own frozen model has met truly new authorized devices."""
import numpy as np
from scipy.special import logsumexp
from experiments.pamf_phase2_practical.io import require
from . import group_transport_verifier as transport,group_risk_verifier as policy
from .component_agreement_verifier import BIRTH,KEYS

VERSION="osr-delayed-cohort-v1"
RULES=("delayed","first","later","matched","blend","tight","relax","initial_free",
       "hold","group","plain","agreement")
RAW=("delay_new","delay_hold","delay_first","delay_unconditional")
PREV=(0,)+BIRTH[:-1]


def arrival(x,winner):
    n=x.shape[1]
    old=PREV[BIRTH.index(n)]
    z=transport.arrival(x,winner)
    _,named,_=policy.components(x)
    full=logsumexp(named[:,old:],axis=1)-np.log(n-old)
    return np.column_stack((z,full,winner>=old))


def normalizer(episodes):
    return np.concatenate(episodes) if episodes else np.empty((0,7))


def correction(ref,n):
    ix=BIRTH.index(n)
    history=ref[ref[:,4]<n,:5]
    future=ref[ref[:,4]==n]
    original=transport.bias(history,n,n-PREV[ix])[0]
    require(len(future)>0,"Need genuinely new support at this prefix")
    chosen=future[:,6]>0.
    mass=np.exp(future[:,5])
    # One device carries five records. At six all proposals are necessarily in the same group.
    unconditional=np.log(mass.mean())
    regularized=unconditional if ix==0 else np.log((mass[chosen].sum()+5.*np.exp(original))/(chosen.sum()+5.))
    return float(regularized),float(unconditional),float(original),int(chosen.sum())


def describe(obs,prior):
    n=int(obs[0,4])
    a,b,c,k=correction(np.concatenate((prior,obs)),n)
    return dict(count=len(obs),reference=len(prior),old=n,chosen=k,before=c,after=a,all=b,
                mean=float(np.exp(obs[:,5]-c).mean()))


def changes(initial,raw,ref,n):
    a,b,_,_=correction(ref,n)
    z=raw-a
    average=raw-b
    return np.stack((z,z if n==6 else initial,initial if n==6 else z,average,
             .5*(initial+z),np.minimum(initial,z),np.maximum(initial,z),raw if n==6 else initial),axis=2)


def step(observation,bias,past=None):
    n=observation.shape[1]
    i=BIRTH.index(n)
    old=PREV[i]
    require(bias.shape==(5*(n-6),7) and
           ((not i and past is None) or (i and past is not None and
            past.shape==(len(observation),old,13))),"Stale delayed references")
    block=transport.part(observation,bias[:,:5],old,n)
    out=np.empty((len(observation),n,13))
    if i:
        out[:,:old]=past
        j=PREV[i-1]
        out[:,j:old,:8]=changes(past[:,j:old,8],past[:,j:old,12],bias,old)
    out[:,old:,:8]=block[:,:,:1]
    out[:,old:,8:]=block[:,:,[0,1,4,5,7]]
    return out,block[:,:1,0]


def fuse(margin,stage,current):
    joint=margin[:,:,None]+np.tanh(.5*stage[:,:,:12])
    return np.concatenate((joint,stage[:,:,[0,8,1,3]]),axis=2)


def verify_one(base,observation,bias,*,name,names,registered_at):
    require(registered_at in BIRTH and len(names)==registered_at and name in names
            and next(n for n in BIRTH if n>names.index(name))==registered_at
            and observation.shape==(len(names),len(KEYS)) and np.isfinite(base)
            and bias.ndim==2 and bias.shape[1]==7 and np.isfinite(bias).all()
            and len(bias) in tuple(5*(n-6) for n in BIRTH if n>=registered_at),
            "Incompatible enrollment references")
    n=registered_at
    j=BIRTH.index(n)
    initial=transport.part(observation[None],bias[bias[:,4]<n,:5],PREV[j],n)
    t=initial[0,0,0]
    if len(bias)>5*(n-6):
        t=initial[0,0,7]-correction(bias,n)[0]
    margin=float(base+np.tanh(.5*t))
    return dict(candidate=name,accepted=margin>=0.,margin=margin,output=name if margin>=0. else None)
