"""Transport winner and nonwinner masses across changing roster sizes."""
import numpy as np
from scipy.special import logsumexp
from experiments.pamf_phase2_practical.io import require
from . import component_agreement_verifier as base,group_risk_verifier as prior

VERSION="osr-transported-group-risk-v1"
BIRTH,KEYS=base.BIRTH,base.KEYS
FIELDS=("scaled","group","winner","share","plain","agreement","recent")
RULES=FIELDS+("uncorrected","current","named","positive","veto")
RAW=("scaled_group","scaled_winner","scaled_share","scaled_plain")


def arrival(x,winner):
    t=prior.arrival(x,winner)
    return np.column_stack((t,np.full(len(x),x.shape[1],float)))


def normalizer(episodes):
    return np.concatenate(episodes) if episodes else np.empty((0,5))


def expected(ref,n,size):
    old=ref[:,4]
    require(np.all(old>=6.) and size>=2 and n>=size and np.isfinite(ref).all(),"Invalid old roster")
    selected=ref[:,0]+np.log(n/old)
    other=ref[:,1]+np.log((1.-1./old)/(1.-1./n))
    group=prior.log_group(selected,other,size)
    probability=group-ref[:,2]+np.log(size/n)
    unadjusted=prior.log_group(ref[:,0],ref[:,1],size)
    return np.column_stack((group,unadjusted,selected,probability,ref[:,2],ref[:,3]))


def bias(ref,n,size):
    if not len(ref):
        return np.zeros(len(FIELDS))
    x=expected(ref,n,size)
    t=logsumexp(x,axis=0)-np.log(len(x))
    recent=x[ref[:,4]==ref[:,4].max(),0]
    return np.r_[t,logsumexp(recent)-np.log(len(recent))]


def describe(obs,prior):
    n=int(obs[0,4])
    size=len(obs)//5
    x=expected(obs,n,size)
    all_terms=np.column_stack((x,x[:,0]))
    b=bias(prior,n,size)
    return dict(count=len(obs),reference=len(prior),mean=np.exp(all_terms).mean(0).tolist(),
                fraction=(all_terms>b).mean(0).tolist(),exp_mean=np.exp(all_terms-b).mean(0).tolist())


def part(x,ref,old,n):
    full,named,agree=prior.components(x)
    winners=named[:,old:n]
    size=n-old
    group=logsumexp(winners,axis=1)-np.log(size)
    def spread(v):
        return np.broadcast_to(v[:,None],winners.shape)
    g=spread(group)
    s=spread(group-full+np.log(size/n))
    values=np.stack((g,g,winners,s,spread(full),spread(agree),g),axis=2)
    calibrated=values-bias(ref,n,size) if len(ref) else np.zeros_like(values)
    return np.concatenate((calibrated,g[:,:,None],winners[:,:,None]),axis=2)


def step(observation,bias,past=None):
    n=observation.shape[1]
    j=BIRTH.index(n)
    require(bias.shape==(5*(n-6),5) and
            ((j==0 and past is None) or (j>0 and past is not None and
             past.shape==(len(observation),BIRTH[j-1],len(FIELDS)+2))),"Stale prefix")
    old=BIRTH[j-1] if j else 0
    new=part(observation,bias,old,n)
    return (np.concatenate((past,new),axis=1) if j else new),new[:,:1,0]


def fuse(margin,stage,current):
    scores=base.fuse(margin,stage,current)
    scores[:,:,-4:]=stage[:,:,[0,2,3,4]]
    return scores


def verify_one(base,observation,bias,*,name,names,registered_at):
    require(registered_at in BIRTH and len(names)==registered_at and name in names
            and next(n for n in BIRTH if n>names.index(name))==registered_at
            and observation.shape==(len(names),len(KEYS)) and np.isfinite(base)
            and bias.shape==(5*(registered_at-6),5) and np.isfinite(bias).all(),
            "Incompatible birth roster")
    old=((0,)+BIRTH[:-1])[BIRTH.index(registered_at)]
    t=part(observation[None],bias,old,registered_at)[0,0,0]
    margin=float(base+np.tanh(.5*t))
    return dict(candidate=name,accepted=margin>=0.,margin=margin,output=name if margin>=0. else None)
