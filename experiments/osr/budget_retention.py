"""Incremental boundary retention using trusted repeated names on the same observation.

Historical terms are produced by snapshot classifiers on this packet only.
No traffic history, test label, query calibration or fixed acceptance mass.
"""
from dataclasses import dataclass
from time import perf_counter
import sys

import numpy as np

from experiments.pamf_phase2_practical.io import read,write,require
from experiments.pamf_phase2_practical.scalr_pilot import runtime
from . import budget_temporal as timeline,budget_shrink as risk,budget_nomination as nom
from . import budget_hit as hit,budget_committee as ensemble
from .budget_interface import check,panel,POSITION,published,original,support,FIRST
from .budget_risk import cpu_smoke


VERSION='same-nomination-retention-v1'
PRIMARY='retained_boundary'
ARMS=(PRIMARY,'same_one_step','agree_both','same_all','uniform','group_balanced',
      'unconditional','prior','field','anchor_lr')


def reliability(old,now,y,m):
    require(old.shape==now.shape==(len(y),2) and (old>=0).all() and (old<m).all(),
            'Wrong pre-enrollment nominations')
    equal=old==now
    # Count persistent old impostors, including an incoming TX still matched to the
    # same wrong old name. The current enrollment labels are now authorized.
    total=np.stack([np.bincount(a[e],minlength=m) for a,e in zip(old.T,equal.T,strict=True)])
    right=np.stack([np.bincount(a[e&(a==y)],minlength=m) for a,e in zip(old.T,equal.T,strict=True)])
    trust=np.maximum(0.,(2.*right-total)/(total+1.))
    return trust,total,right


@dataclass(frozen=True)
class Policy:
    names: tuple
    ids: tuple
    trust: np.ndarray

    @classmethod
    def load(cls,path,state,sid,old):
        with np.load(path,allow_pickle=False) as f:
            require(str(f['version'])==VERSION and tuple(f['names'])==state.names
                    and tuple(f['ids'])==state.ids and str(f['sid'])==sid and f['trust'].shape==(2,old),
                    'Incorrect retention state')
            return cls(state.names,state.ids,f['trust'])


def calibrate(c,root,out,held):
    previous=None
    roster=timeline.Snapshot((),(),())
    old=0
    states=[]
    for n,sid,names,ids,_,_ in support(root.parent,c):
        tic=perf_counter()
        roster=roster.extend(names,ids)
        known=[]
        extra=[]
        samples=np.asarray(roster.ids).reshape(n,20)
        for j in range(2):
            with np.load(held/f'held-{j}-{n}.npz',allow_pickle=False) as f:
                require(str(f['version'])==nom.VERSION and str(f['sid'])==sid and tuple(f['names'])==roster.names
                    and np.array_equal(samples[:,10*j:10*(j+1)].ravel(),f['train_ids'])
                    and np.array_equal(samples[:,10*(1-j):10*(2-j)].ravel(),f['probe']),
                    'Inconsistent held enrollment folds')
                known.append(f['known'].argmax(1))
                if old:
                    require(f['arrivals'].shape==((n-old)*10,old,2),'Wrong number of arriving probes')
                    extra.append(f['arrivals'].argmax(1))
        if old:
            before=np.concatenate([np.concatenate((a,b)) for a,b in zip(previous,extra,strict=True)])
            y=np.tile(np.repeat(np.arange(n),10),2)
            trust,total,right=reliability(before,np.concatenate(known),y,old)
        else:
            trust,total,right=[np.zeros((2,0)) for _ in range(3)]
        path=out/f'osr-{n}.npz'
        with path.open('xb') as f:
            np.savez(f,names=roster.names,ids=roster.ids,version=VERSION,sid=sid,trust=trust,total=total,right=right)
        stats=dict(n=n,sid=sid,count=len(roster.ids),detector_bytes=path.stat().st_size,
                   stable_pairs=int(total[0].sum()),stable_right=int(right[0].sum()),
                   trusted_names=int((trust[0]>0).sum()),fit_s=perf_counter()-tic)
        states.append((Policy.load(path,roster,sid,old),stats))
        previous=known
        old=n
        print('RETENTION_FROZEN',n,stats['stable_pairs'],stats['trusted_names'],flush=True)
    return states


def combine(current,history,trust):
    """Signed averaging protects both previously rejected and previously accepted names."""
    return (current+trust*history)/(1.+trust)


def advance(policy,p,a,s,anchor,base,previous):
    n=len(policy.names)
    old=policy.trust.shape[1]
    require(p.shape==a.shape==s.shape==anchor.shape==base.shape and
            np.all((p>=0)&(p<n)&(a>=0)&(a<n)) and
            (old==0)==(previous is None),'Missing previous registration decision')
    if old==0:
        results=np.column_stack([s]*8+[base,anchor])
        counts=np.ones(len(s))
    else:
        last_p,last_a,before,counts=previous
        require((last_p<old).all() and (last_a<old).all(),'Future proposal in a previous decision')
        persistent=p==last_p
        same_anchor=a==last_a
        w=policy.trust[0,last_p]*persistent
        v=policy.trust[1,last_a]*same_anchor
        agreed=persistent&same_anchor&(a==p)
        equal=old/n
        results=np.column_stack((combine(s,before[:,0],w),combine(s,before[:,7],w),
                  combine(s,before[:,2],w*agreed),combine(s,before[:,3],counts*persistent),
                  combine(s,before[:,4],persistent.astype(float)),combine(s,before[:,5],equal*w),
                  combine(s,before[:,6],(p<old).astype(float)),s,base,combine(anchor,before[:,-1],v)))
        counts=np.where(persistent,counts+1.,1.)
    require(results.shape==(len(p),len(ARMS)) and np.isfinite(results).all(),'Invalid retention output')
    return p,a,results,counts


def run(path,config):
    c,rt,root=runtime(config)
    check(c)
    if path=='score':
        from .budget_score import score
        score(root,c,ARMS,PRIMARY)
        return
    require(path=='osr' and c['verifier']=='budget_retention' and c['cpu_only']
          and c['policy_run']==ensemble.POLICY[panel(c)==FIRST]
          and c['held_run']==hit.HELD[panel(c)==FIRST],'Wrong policy lineage')
    held=root.parent/c['held_run']/'osr'
    prior=root.parent/c['policy_run']/'osr'
    for parent,key in ((held,nom.PRIMARY),(prior,risk.PRIMARY)):
        meta=read(parent/'complete.json')
        require(meta['run']==parent.parent.name and meta['upstream']==panel(c)
                and meta['base']==c['detector_run'] and meta['signature']==c['signature_run']
                and meta['space']==POSITION and meta['primary']==key,'Incompatible reference states')
    cpu_smoke(c,rt,published(rt['project'],c,'scalr_pooled_run'))
    out=root/path
    out.mkdir()
    states=calibrate(c,root,out,held)
    print('ALL_RETENTION_WEIGHTS_FROZEN',flush=True)
    cap,_=original(root.parent)
    with np.load(cap/'query.npz',allow_pickle=False) as f:
        require(set(f)=={'ids','iq'},'Unexpected packet fields')
        keys=f['ids']
    require(len(keys)==len(set(keys)) and not set(keys)&set(states[-1][0].ids),'Invalid packet list')
    previous=None
    single=None
    for policy,row in states:
        n=row['n']
        with np.load(prior/f'pred-{n}.npz',allow_pickle=False) as f:
            require(np.array_equal(keys,f['ids']) and tuple(f['names'])==policy.names and
                    tuple(f['support_ids'])==policy.ids and str(f['sid'])==row['sid']
                    and tuple(f['arms'])==risk.ARMS,'Changed prefix, proposal or packet order')
            p,a=f['pred'],f['anchor']
            s,other,base=(f['scores'][:,risk.ARMS.index(k)] for k in (risk.PRIMARY,'anchor_lr','field'))
        t=perf_counter()
        single=advance(policy,p[:1],a[:1],s[:1],other[:1],base[:1],single)
        mid=perf_counter()
        previous=advance(policy,p,a,s,other,base,previous)
        result=previous[2]
        require(np.allclose(result[:1],single[2]),'Unknown packet stream interaction')
        row.update(B1_detector_s=mid-t,detector_s=perf_counter()-mid)
        with (out/f'pred-{n}.npz').open('xb') as f:
            np.savez(f,ids=keys,names=policy.names,sid=row['sid'],support_ids=policy.ids,
                     arms=ARMS,pred=p,anchor=a,scores=result)
        print('RETENTION_PREDICTED',n,flush=True)
    write(out/'complete.json',dict(run=c['run_id'],space=POSITION,arms=ARMS,primary=PRIMARY,
          packets=len(keys),stages=[r for _,r in states],upstream=panel(c),base=c['policy_run']))
    print('ALL_PREDICTIONS_FROZEN',flush=True)


if __name__=='__main__':
    run(*sys.argv[1:])
