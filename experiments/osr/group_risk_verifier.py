"""Account for the winner's selection when testing an evidence pool for one admission batch."""
import numpy as np
from scipy.special import logsumexp
from experiments.pamf_phase2_practical.io import require
from . import projected_roster_verifier as projected,component_agreement_verifier as original

VERSION="osr-proposed-group-risk-v1"
BIRTH,KEYS=original.BIRTH,original.KEYS
FIELDS=("group","unadjusted","selected","background","plain","agreement","share")
RULES=FIELDS+("uncorrected","current","named","positive","veto")
RAW=("group_cal","group_base","group_selected","group_raw")


def components(x):
    t=np.asarray(x,dtype=float)
    require(t.ndim==3 and t.shape[1] in BIRTH and t.shape[2]==len(KEYS) and np.isfinite(t).all(),
            "Expected one score in every channel for each candidate")
    raw=t[:,:,0]
    z=raw-raw.mean(1,keepdims=True)
    z/=z.std(1,keepdims=True).clip(1.e-10)
    pooled,named=projected.score(z,np.sqrt(2.*np.log(t.shape[1])))
    return pooled,named,original.evidence(t)[0][:,0]


def arrival(x,winner):
    n=x.shape[1]
    full,named,agreement=components(x)
    require(winner.shape==(len(x),) and winner.dtype.kind in "iu" and
            np.all((winner>=0)&(winner<n)),"Need an actual old-gallery winner")
    selected=named[np.arange(len(x)),winner]
    rest=logsumexp(np.where(np.arange(n)==winner[:,None],-np.inf,named),axis=1)-np.log(n-1.)
    return np.column_stack((selected,rest,full,agreement))


def normalizer(episodes):
    return np.concatenate(episodes) if episodes else np.empty((0,4))


def log_group(selected,other,size):
    return np.logaddexp(selected,other+np.log(size-1.))-np.log(size)


def correction(ref,size):
    if len(ref)==0:
        return np.zeros(5)
    means=logsumexp(ref,axis=0)-np.log(len(ref))
    return np.r_[log_group(means[0],means[1],size),means]


def describe(obs,prior):
    m=len(obs)//5
    b=correction(prior,m)
    adjusted=log_group(obs[:,0],obs[:,1],m)
    columns=np.column_stack((adjusted,obs))
    return dict(count=len(obs),reference=len(prior),mean=np.exp(columns).mean(0).tolist(),
                fraction=(columns>b).mean(0).tolist(),exp_mean=np.exp(columns-b).mean(0).tolist())


def part(x,ref,begin,end):
    full,named,agreement=components(x)
    u=named[:,begin:end]
    width=end-begin
    mass=logsumexp(u,axis=1)-np.log(width)
    b,j,o,c,d=correction(ref,width)
    except_one=np.where(np.eye(width,dtype=bool),-np.inf,u[:,None,:])
    background=logsumexp(except_one,axis=2)-np.log(width-1.)
    def repeat(a):
        return np.broadcast_to(a[:,None],u.shape)
    terms=np.stack((repeat(mass-b),repeat(mass-c),u-j,background-o,repeat(full-c),
                    repeat(agreement-d),repeat(mass-full)),axis=2)
    if not len(ref):
        terms.fill(0.)
    return np.concatenate((terms,repeat(mass)[:,:,None],u[:,:,None]),axis=2)


def step(observation,bias,past=None):
    n=observation.shape[1]
    j=BIRTH.index(n)
    require(bias.shape==(5*(n-6),4) and
            ((j==0 and past is None) or (j>0 and past is not None and
             past.shape==(len(observation),BIRTH[j-1],len(FIELDS)+2))),"Stale nomination history")
    old=BIRTH[j-1] if j else 0
    t=part(observation,bias,old,n)
    table=np.concatenate((past,t),axis=1) if old else t
    return table,t[:,:1,0]


def fuse(base,stage,current):
    out=original.fuse(base,stage,current)
    out[:,:,-4:]=stage[:,:,[0,1,2,4]]
    return out


def verify_one(base,observation,bias,*,name,names,registered_at):
    require(registered_at in BIRTH and len(names)==registered_at and name in names
            and next(n for n in BIRTH if n>names.index(name))==registered_at
            and observation.shape==(len(names),len(KEYS)) and np.isfinite(base)
            and bias.shape==(5*(registered_at-6),4) and np.isfinite(bias).all(),
            "Incompatible birth roster")
    prev=(0,)+BIRTH[:-1]
    old=prev[BIRTH.index(registered_at)]
    v=part(observation[None],bias,old,registered_at)[0,0,0]
    margin=float(base+np.tanh(.5*v))
    return dict(candidate=name,accepted=margin>=0.,margin=margin,output=name if margin>=0. else None)
