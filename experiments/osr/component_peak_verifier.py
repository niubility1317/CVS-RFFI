"""Compare a shared extreme name against marginal angular evidence in each public channel."""
import numpy as np
from scipy.special import logsumexp
from experiments.pamf_phase2_practical.io import require
from . import projected_roster_verifier as projected,component_agreement_verifier as base

VERSION="osr-concentrated-name-v1"
BIRTH,KEYS=base.BIRTH,base.KEYS
FIELDS=("common","raw","native","mean","both","difference","plain")
RULES=FIELDS+("uncorrected","current","selected","positive","veto")
RAW=("peak_common","peak_raw","peak_both","peak_plain")


def evidence(observation):
    x=np.asarray(observation,dtype=float)
    require(x.ndim==3 and x.shape[1] in BIRTH and x.shape[2]==len(KEYS) and np.isfinite(x).all(),
            "Expected named measurement vectors")
    n=x.shape[1]
    a=x[:,:,[0,2]]
    a-=a.mean(1,keepdims=True)
    a/=a.std(1,keepdims=True).clip(1.e-10)
    raw,native=np.moveaxis(a,2,0)
    shift=np.sqrt(2.*np.log(n))
    joint,named=projected.score(raw+native,shift)
    first,p=projected.score(raw,shift)
    second,q=projected.score(native,shift)
    average=np.logaddexp(first,second)-np.log(2.)
    both=logsumexp(p+q,axis=1)-np.log(n)
    diff=projected.score(raw-native,shift)[0]
    original=base.evidence(x)[0][:,0]
    return np.column_stack((joint,first,second,average,both,diff,original)),named


def normalizer(episodes):
    return np.concatenate(episodes) if episodes else np.empty((0,len(FIELDS)))


def offset(ref):
    return logsumexp(ref,axis=0)-np.log(len(ref)) if len(ref) else np.zeros(len(FIELDS))


def describe(obs,prior):
    corrected=obs-offset(prior)
    return dict(count=len(obs),reference=len(prior),mean=obs.mean(0).tolist(),
                fraction=(corrected>0.).mean(0).tolist(),exp_mean=np.exp(corrected).mean(0).tolist())


def step(observation,bias,past=None):
    n=observation.shape[1]
    j=BIRTH.index(n)
    require(bias.shape==(5*(n-6),len(FIELDS)) and
            ((j==0 and past is None) or (j>0 and past is not None and
             past.shape==(len(observation),BIRTH[j-1],len(FIELDS)+2))),"Wrong birth stages")
    x,named=evidence(observation)
    z=x-offset(bias) if j else np.zeros_like(x)
    old=BIRTH[j-1] if j else 0
    table=np.empty((len(x),n,len(FIELDS)+2))
    if j:
        table[:,:old]=past
    table[:,old:,:len(FIELDS)]=z[:,None,:]
    table[:,old:,-2]=x[:,0,None]
    table[:,old:,-1]=named[:,old:]
    return table,z[:,0,None]


def fuse(margin,stage,current):
    scores=base.fuse(margin,stage,current)
    scores[:,:,-4:]=stage[:,:,[0,1,4,6]]
    return scores


def verify_one(base,observation,bias,*,name,names,registered_at):
    require(registered_at in BIRTH and len(names)==registered_at and name in names
            and next(n for n in BIRTH if n>names.index(name))==registered_at
            and observation.shape==(len(names),len(KEYS)) and np.isfinite(base)
            and bias.shape==(5*(registered_at-6),len(FIELDS)) and np.isfinite(bias).all(),
            "Incompatible birth roster")
    t=evidence(observation[None])[0][0,0]
    z=t-offset(bias)[0] if len(bias) else 0.
    result=float(base+np.tanh(.5*z))
    return dict(candidate=name,accepted=result>=0.,margin=result,output=name if result>=0. else None)
