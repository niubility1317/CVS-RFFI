"""Repeat each virtual identity with independent source-L donors and channel draws."""
import numpy as np
import torch

from . import virtual
from .source import require, simulate
from .worker import SCENES, array

SEED = 2027010296
VIEWS = 4
PLANS = {f'{family}{packet}{support}_e75':[packet=='Pack', support=='Cycle']
         for support in ('Fixed','Cycle') for family in ('tone','field') for packet in ('Chan','Pack')}
SCREENS = {k:['field' if k.startswith('field') else 'tone','Flip',1/16,16] for k in PLANS}


def donors(base):
    """Exclude all eleven original packet donors and the four E50 preview donors."""
    from .profile_screen import extra_draws
    require(base.ndim==3 and base.shape[0]==15 and base.shape[2]==11, 'Invalid packet slots')
    chosen = np.concatenate((base,extra_draws(base)),axis=-1)
    rng = np.random.default_rng(SEED)
    for _ in range(11*(VIEWS-1)):
        ids = rng.integers(420,size=base.shape[:2])
        duplicate = (chosen==ids[...,None]).any(-1)
        while duplicate.any():
            ids[duplicate] = rng.integers(420,size=int(duplicate.sum()))
            duplicate = (chosen==ids[...,None]).any(-1)
        chosen = np.concatenate((chosen,ids[...,None]),axis=-1)
    require((np.diff(np.sort(chosen,axis=-1),axis=-1)>0).all(), 'Overlapping packet donors')
    return chosen[...,15:].reshape(*base.shape[:2],VIEWS-1,11)


def round_robin(keys, size, variants):
    """Advance exactly once for each observed identity and condition, independent of minibatch order."""
    require(keys.ndim==2 and keys.min()>=0 and keys.max()<size
            and np.all(np.diff(np.sort(keys,axis=1),axis=1)>0), 'Expected distinct devices per update')
    counts = np.zeros(size,dtype=np.int64)
    phase = np.empty_like(keys)
    for i,batch in enumerate(keys):
        phase[i] = counts[batch] % variants
        counts[batch] += 1
    return phase, int(np.minimum(counts,variants).sum()), np.bincount(phase.ravel(),minlength=variants).tolist()


@torch.no_grad()
def build(bank, source, full, residual, draws, plan, channel_seed):
    x,order,rx,day,ids = source
    require(len(x)==len(ids)==6300 and order.shape==(15,6,70) and plan in PLANS.values()
            and full.shape==(15,1728,256) and residual.shape==(15,420,256)
            and draws.shape==(15,1728,11) and bank.ids.shape==(5550,432), 'Expected the full L episode')
    varied, cycle = plan
    extra = donors(draws)
    def put(a):
        return torch.utils.dlpack.from_dlpack(np.ascontiguousarray(a)).to(full.device)
    def iq(z):
        z=virtual.normalize(z)
        return torch.stack((z.real,z.imag),dim=-2)
    # Packet positions and hardware are fixed across all comparisons. Only the residual
    # changes under Pack. Keep channel keys paired by always using the original slot.
    days = torch.arange(15,device=full.device)[:,None]
    q = bank.queries.new_empty((VIEWS,*bank.queries.shape))
    q[0].copy_(bank.queries)
    s = bank.support.new_empty((VIEWS,*bank.support.shape)) if cycle else bank.support[None]
    if cycle:
        s[0].copy_(bank.support)
    for v in range(1,VIEWS):
        if cycle:
            noise = residual[days[:,:,None],put(extra[:,:,v-1,:5])]
            s[v].copy_(iq(full[:,:,None]+noise))
        for scene, tag in enumerate(SCENES[1:]):
            original = draws[:,:,5+scene]
            take = extra[:,:,v-1,5+scene] if varied else original
            clean = array(iq(full+residual[days,put(take)])).reshape(-1,2,256)
            who = np.take_along_axis(order.reshape(15,420),original,axis=1).ravel()
            keys = [f'{ids[k]}:virtual:{i%1728}:repeat:{v}' for i,k in enumerate(who)]
            y = put(simulate(clean,range(len(who)),rx[who],day[who],keys,tag,training_seed=channel_seed))
            q[v,scene].copy_(iq(torch.complex(y[:,0],y[:,1])).view(15,1728,2,256))
            print('SOURCE_REPEAT_POOL',tag,v,len(who),flush=True)
        require(bool(q[v].isfinite().all()), 'Invalid repeated query')
    require(bool(s.isfinite().all()), 'Invalid repeated reference')
    seen = array(bank.ids)
    qcell = np.array([scene*15+b for scene,a,b,*_ in bank.plan])
    scell = np.array([a for _,a,*_ in bank.plan])
    qv,nq,qcount = round_robin(qcell[:,None]*1728+seen,6*15*1728,VIEWS)
    sv,ns,scount = round_robin(scell[:,None]*1728+seen[:,:72],15*1728,len(s))
    bank.info.update(repeat_plan=plan,repeat_seed=SEED,repeat_views=VIEWS,
                     original_query_keys=bank.info['unique_recipes'],unique_recipes=nq,
                     query_pool=6*15*1728*VIEWS,unique_support_packets=5*ns,
                     support_pool=5*15*1728*len(s),query_visits=qcount,support_visits=scount)
    bank.queries,bank.support = q,s
    return put(qv),put(sv)


def batch(bank,i):
    v,u=bank.rotation
    scene,a,b,*_=bank.plan[i]
    ids=bank.ids[i]
    query=bank.queries[v[i],scene,b,ids]
    support=bank.support[u[i],a,ids[:72]].reshape(-1,2,256)
    return torch.cat((query,support))
