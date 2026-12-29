"""A portable agreement test for named score vectors exposed by a frozen proposer."""
import numpy as np
from scipy.special import logsumexp,softmax
from experiments.pamf_phase2_practical.io import require

VERSION="osr-prefix-agreement-v1"
KEYS=("raw","local","native","prototype","neighbor","simplex")
PAIRS=((0,2),(0,1),(0,4),(2,4),(0,3),(0,5))
FIELDS=("coupled","local","joint","native_joint","prototype","simplex","average")
RULES=FIELDS+("uncorrected","current","selected","positive","veto")
RAW=("component_cal","component_uncal","component_joint","component_native")
BIRTH=(6,11,16,26)


def evidence(observation):
    # Larger is better in each column. Each row is an independent, single-packet experiment.
    x=np.asarray(observation,dtype=float)
    require(x.ndim==3 and x.shape[2]==len(KEYS) and x.shape[1] in BIRTH and np.isfinite(x).all(),
            "Expected six aligned scores for each registered name")
    centered=x-x.mean(1,keepdims=True)
    p=softmax(centered/centered.std(1,keepdims=True).clip(1.e-10),axis=1)
    n=x.shape[1]
    pairs=np.column_stack([np.log(n*(p[:,:,i]*p[:,:,j]).sum(1)) for i,j in PAIRS])
    average=logsumexp(pairs,axis=1)-np.log(len(PAIRS))
    named=np.log(n*n*p[:,:,0]*p[:,:,2])
    return np.column_stack((pairs,average)),named


def normalizer(episodes):
    if not episodes:
        return np.zeros(len(FIELDS))
    q=np.concatenate(episodes)
    require(q.shape[1:]==(len(FIELDS),) and np.isfinite(q).all(),"Invalid arrival history")
    return logsumexp(q,axis=0)-np.log(len(q))


def step(observation,bias,past=None):
    n=observation.shape[1]
    start=BIRTH.index(n)
    require((start==0 and past is None) or
            (start>0 and past is not None and past.shape==(len(observation),BIRTH[start-1],len(FIELDS)+2)),
            "Missing or stale score prefix")
    values,named=evidence(observation)
    z=values-bias if start else np.zeros_like(values)
    count=0 if start==0 else BIRTH[start-1]
    q=np.empty((len(values),n,len(FIELDS)+2))
    if count:
        q[:,:count]=past
    q[:,count:,:len(FIELDS)]=z[:,None,:]
    q[:,count:,-2]=values[:,0,None]
    q[:,count:,-1]=named[:,count:]
    return q,z[:,0,None]


def fuse(base,stage,current):
    primary=stage[:,:,0]
    x=np.concatenate((stage[:,:,:len(FIELDS)+1],np.broadcast_to(current[:,:,None],(*primary.shape,1)),
                      stage[:,:,-1:],np.maximum(primary,0.)[:,:,None],np.minimum(primary,0.)[:,:,None]),axis=2)
    combined=base[:,:,None]+np.tanh(.5*x)
    raw=stage[:,:,[0,len(FIELDS),2,3]]
    return np.concatenate((combined,raw),axis=2)


def verify_one(base,observation,bias,*,name,names,registered_at):
    """Use the proposal's birth roster and this packet's scores, never another query."""
    require(registered_at in BIRTH and len(names)==registered_at and name in names
            and next(n for n in BIRTH if n>names.index(name))==registered_at
            and observation.shape==(len(names),len(KEYS))
            and bias.shape==(len(FIELDS),) and np.isfinite(bias).all()
            and np.isfinite(base),"Incompatible single-packet hypothesis")
    value=evidence(observation[None])[0][0,0]
    delta=0. if registered_at==6 else float(value-bias[0])
    margin=float(base+np.tanh(.5*delta))
    return dict(candidate=name,accepted=margin>=0.,margin=margin,output=name if margin>=0. else None)
