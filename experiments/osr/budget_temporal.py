"""Registration-time integration of evidence. The time axis is gallery size, not query history."""
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
import sys

import numpy as np
from scipy.special import logsumexp

from experiments.pamf_phase2_practical.io import read,write,require
from experiments.pamf_phase2_practical.scalr_pilot import runtime
from .budget_interface import check,panel,published,original,support,STAGES,POSITION
from .budget_robust import PARENTS
from . import budget_blocks as blocks,budget_replay as replay

PRIMARY='calendar'
ARMS=(PRIMARY,'entry','current','historical','current_named','calendar_named','no_penalty',
      'prefix_floor','entry_mass','current_mass','temporal_median','age_average','static','anchor_lr')
VERSION='integrated-prefix-blocks-v1'


@dataclass(frozen=True)
class Snapshot:
    names: tuple
    ids: tuple
    width: tuple

    def extend(self,names,ids):
        n=len(self.names)+len(names)
        require(n==STAGES[len(self.width)] and len(set(self.names+tuple(names)))==n and
                len(set(self.ids+tuple(ids)))==20*n and len(ids)==len(names)*20,'Invalid registration')
        return Snapshot(self.names+tuple(names),self.ids+tuple(ids),self.width+(n,))

    def save(self,path):
        with path.open('xb') as f:
            np.savez(f,version=VERSION,names=self.names,ids=self.ids,width=self.width)

    @classmethod
    def load(cls,path,names,ids):
        with np.load(path,allow_pickle=False) as f:
            width=tuple(f['width'].tolist())
            require(str(f['version'])==VERSION and tuple(names)==tuple(f['names'])
                    and tuple(ids)==tuple(f['ids']) and width==STAGES[:len(width)]
                    and width[-1]==len(names),'Mismatched declaration')
            return cls(tuple(names),tuple(ids),width)


def lower(x):
    """One sample standard error as a sensitivity penalty, not an independent-sample CI."""
    return x.mean(2)-x.std(2,ddof=1)/np.sqrt(x.shape[2])


def metrics(history,proposal,width):
    require(len(history)==len(width) and tuple(width)==STAGES[:len(history)]
            and all(x.shape==(len(proposal),n,4) for n,x in zip(width,history,strict=True))
            and np.all((proposal>=0)&(proposal<width[-1])),'Missing or future evidence')
    total=width[-1]
    old=0
    integrated=np.empty_like(history[-1])
    arrival=np.empty_like(integrated)
    average=np.empty_like(integrated)
    floor=np.empty(integrated.shape[:2])
    mass=[]
    for i,count in enumerate(width):
        x=np.stack([step[:,old:count] for step in history[i:]])
        # The interval carried by a state ends at the next approval event.
        # Give the live state one count at the endpoint. Never extrapolate to a future event.
        weights=np.diff((*width[i:],total+1)).astype(float)
        weights/=weights.sum()
        integrated[:,old:count]=np.einsum('d,dqib->qib',weights,x)
        arrival[:,old:count]=x[0]
        average[:,old:count]=x.mean(0)
        floor[:,old:count]=np.stack([lower(v) for v in x]).min(0)
        mass.append(lower(x[0]).max(1))
        old=count
    now=lower(history[-1])
    all_states=lower(integrated)
    ix=np.arange(len(proposal))
    sizes=np.diff([0,*width])/total
    return np.column_stack((all_states.max(1),lower(arrival).max(1),now.max(1),
        integrated.mean(2).max(1),now[ix,proposal],all_states[ix,proposal],history[-1].mean(2).max(1),
        floor.max(1),logsumexp(np.stack(mass,axis=1),b=sizes,axis=1),
        logsumexp(now,axis=1)-np.log(total),np.median(integrated,axis=2).max(1),
        lower(average).max(1),history[-1][ix,proposal].mean(1),all_states.max(1))),all_states


def frozen(root,c):
    check(c)
    require(c['block_run']==PARENTS[panel(c)] and c['replay']==panel(c),'Wrong parent run')
    d=root.parent/c['block_run']/'osr'
    meta=read(d/'complete.json')
    require(meta['upstream']==panel(c) and meta['run']==c['block_run'] and meta['space']==POSITION
            and meta['primary']==blocks.PRIMARY and [r['sid'] for r in meta['stages']]==c['splits'],
            'Mismatched block source')
    paths=[Path(v) for v in meta['paths']]
    require(len(paths)==4,'Incomplete subgalleries')
    return d,paths


def enroll(root,c,out,paths):
    stage=Snapshot((),(),())
    states=[]
    for n,sid,names,ids,_,_ in support(root.parent,c):
        stage=stage.extend(names,ids)
        path=out/f'osr-{n}.npz'
        stage.save(path)
        stage=Snapshot.load(path,stage.names,stage.ids)
        for b,p in enumerate(paths):
            with np.load(p/f'clock-{n}.npz',allow_pickle=False) as f:
                require(np.array_equal(f['ids'],np.asarray(stage.ids)[blocks.block_ids(n,b)])
                        and tuple(f['names'])==stage.names,'Mismatched support block')
        states.append((stage,dict(n=n,sid=sid,count=len(stage.ids),detector_bytes=path.stat().st_size)))
    print('CALENDAR_FROZEN',stage.width,flush=True)
    return states


def inputs(root,c,snapshots,d,paths):
    cap,_=original(root.parent)
    with np.load(cap/'query.npz',allow_pickle=False) as f:
        ids=f['ids']
        require(set(f)=={'ids','iq'} and len(set(ids))==len(ids) and
                not set(ids)&set(snapshots[-1][0].ids),'Bad packet binding')
    for stage,row in snapshots:
        n=row['n']
        table=blocks.at_stage(paths,stage,n,ids)
        with np.load(d/f'pred-{n}.npz',allow_pickle=False) as f:
            require(np.array_equal(f['ids'],ids) and str(f['sid'])==row['sid']
                    and tuple(f['names'])==stage.names and tuple(f['support_ids'])==stage.ids
                    and f['arms'][0]==blocks.PRIMARY,'Changed temporal rows')
            p,a,base,z=f['pred'],f['anchor'],f['scores'][:,0],f['episode_score']
        yield stage,row,ids,table,p,a,base,z


def save(out,stage,row,ids,p,a,result,evidence):
    require(np.isfinite(result).all() and np.isfinite(evidence).all(),'Nonfinite output')
    with (out/f"pred-{row['n']}.npz").open('xb') as f:
        np.savez(f,names=stage.names,ids=ids,sid=row['sid'],support_ids=stage.ids,arms=ARMS,
                 pred=p,anchor=a,scores=result,per_name=evidence)


def run(path,config):
    c,rt,root=runtime(config)
    check(c)
    if path=='score':
        from .budget_score import score
        score(root,c,ARMS,PRIMARY)
        return
    require(path=='osr' and c['verifier']=='budget_temporal','Unexpected path')
    d,paths=frozen(root,c)
    replay.device(c,rt,published(rt['project'],c,'scalr_pooled_run'))
    out=root/path
    out.mkdir()
    snapshots=enroll(root,c,out,paths)
    history=[]
    for stage,row,ids,table,p,a,base,z in inputs(root,c,snapshots,d,paths):
        history.append(table.sum(3)+np.tanh(.5*z)[:,None,None])
        tic=perf_counter()
        one=metrics([x[:1] for x in history],p[:1],stage.width)[0]
        mid=perf_counter()
        scores,evidence=metrics(history,p,stage.width)
        row.update(B1_detector_s=mid-tic,detector_s=perf_counter()-mid)
        require(np.allclose(scores[:1],one) and np.allclose(scores[:,ARMS.index('static')],base),
                'Changed reference decision or probe coupling')
        save(out,stage,row,ids,p,a,scores,evidence)
    write(out/'complete.json',dict(run=c['run_id'],space=POSITION,arms=ARMS,primary=PRIMARY,packets=len(ids),
          stages=[r for _,r in snapshots],upstream=panel(c),base=c['block_run']))
    print('ALL_PREDICTIONS_FROZEN',flush=True)


if __name__=='__main__':
    run(*sys.argv[1:])
