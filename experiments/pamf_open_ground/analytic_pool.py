"""Independent analytic TX families. Roles rotate within each radio population."""
import numpy as np
import torch
from torch.nn import functional as F

from .source import require
from . import synthetic

START=2026124000
POOLS=60
PER_STEP=15
N_STEPS=5550
PLANS={"wave6":[0.006,0,0,0,0],"wave18":[0.018,0,0,0,0],"wave54":[0.054,0,0,0,0],"wave162":[0.162,0,0,0,0],"near54":[0.054,0.5,0,0,0],"class54":[0.054,0,0.018,0,0],"balance54":[0.054,0,0,0.018,0],"flip54":[0.054,0,0,0,1]}
COLUMNS=['wave_rank','wave_near','wave_ce','wave_calibration','wave_accept','wave_reject',
         'wave_ordered','wave_hit','wave_added']


def schedule(steps=N_STEPS):
    require(steps==N_STEPS,'Expected all E75 updates')
    rng=np.random.default_rng(START+800)
    pools=np.concatenate([rng.permutation(POOLS) for _ in range((steps+3)//4)])
    pools=pools[:steps*PER_STEP].reshape(steps,PER_STEP)
    # Each task uses six clean five-shot supports and all 36 noisy queries.
    bank=np.arange(36)
    visits=np.bincount(pools.ravel())
    records=np.empty((steps,PER_STEP,66),dtype=np.int64)
    histogram=np.zeros((POOLS,36),dtype=np.int64)
    scenarios=np.zeros(6,dtype=np.int64)
    for j,count in enumerate(visits):
        time,slot=np.where(pools==j)
        for i,(a,b,sc,k,u) in enumerate(synthetic.schedule(START+j,(int(count)+5)//6)[:count]):
            support=(((j*6+a)*36+k[:,None])*11+np.arange(5)).ravel()
            other=np.ones(36,dtype=bool)
            other[k]=False
            other[u]=False
            probes=((j*6+b)*36+np.concatenate((k,u,bank[other])))*11+5+sc
            records[time[i],slot[i],:30]=support
            records[time[i],slot[i],30:]=probes
            histogram[j,k]+=1
            scenarios[sc]+=1
    require(int(histogram.min())>0 and int(scenarios.sum())==steps*PER_STEP,'Unbalanced enrollment')
    return records,dict(seed_start=START,populations=POOLS,profiles=36*POOLS,
                        known_per_profile_min=int(histogram.min()),known_per_profile_max=int(histogram.max()),
                        known=steps*PER_STEP*6,unknown=steps*PER_STEP*30,support=steps*PER_STEP*30,
                        distinct_queries=int(np.unique(records[:,:,30:]).size),
                        distinct_unknown=int(np.unique(records[:,:,36:]).size),
                        scenarios=scenarios.tolist())


class Bank:
    def __init__(self,steps,device,flip):
        indices,self.info=schedule(steps)
        if flip:
            # Complementary roles while retaining the physical registration and the same IQ.
            first=indices[:,:,30:36].copy()
            indices[:,:,30:36]=indices[:,:,36:42]
            indices[:,:,36:42]=first
            self.info['distinct_unknown']=int(np.unique(indices[:,:,36:]).size)
        self.index=torch.utils.dlpack.from_dlpack(indices).to(device)
        self.data=torch.empty(POOLS,6,36,11,2,256,device=device,dtype=torch.float32)
        for j in range(POOLS):
            x=synthetic.synthesize(START+j,'blend',True)
            self.data[j].copy_(torch.utils.dlpack.from_dlpack(x))
            if (j+1)%10==0:
                print('ANALYTIC_POOL',j+1,POOLS,flush=True)
        self.data=self.data.reshape(-1,2,256)

    def batch(self,i):
        return self.data[self.index[i].reshape(-1)]


def objective(z,tau,weights):
    w,near,ce_weight,cal_weight,_=weights
    require(z.shape==(PER_STEP*66,160),'Missing analytic examples')
    h=F.normalize(z,dim=1).reshape(PER_STEP,66,160)
    center=F.normalize(h[:,:30].reshape(PER_STEP,6,5,160).mean(2),dim=-1)
    scores=h[:,30:]@center.transpose(1,2)
    known=scores[:,:6]
    g=known.diagonal(dim1=1,dim2=2)
    u=scores[:,6:].amax(-1)
    logits=40.*(u[:,:,None]-g[:,None,:]+.01)
    cost=F.softplus(logits)
    base=cost.mean()
    hard=cost[:,:6].mean()
    ce=F.cross_entropy(40.*known.reshape(-1,6),torch.arange(6,device=z.device).repeat(PER_STEP))
    calibrated=.5*(F.softplus(40*(tau-g)).mean()+F.softplus(40*(u-tau)).mean())
    loss=w*((1.-near)*base+near*hard)+ce_weight*ce+cal_weight*calibrated
    hit=(known.amax(-1)==g).float()
    accepted=(hit*(g>=tau)).mean()
    return loss,torch.stack([base,hard,ce,calibrated,accepted,(u<tau).float().mean(),
                            (g[:,None,:]>u[:,:,None]).float().mean(),hit.mean(),loss]).detach()
