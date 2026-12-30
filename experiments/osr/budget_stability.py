"""Robustness to missing enrollment blocks across the actual release sequence."""
from time import perf_counter
import sys
import numpy as np

from experiments.pamf_phase2_practical.io import write,require
from experiments.pamf_phase2_practical.scalr_pilot import runtime
from .budget_interface import STAGES,POSITION,check,panel,published
from . import budget_replay as replay,budget_temporal as previous

PRIMARY='one_missing'
ARMS=(PRIMARY,'current_only','after_intersection','majority','trimmed_midpoint','lower_half','drop_date',
      'paired_dropout','student','multiplicity','jackknife','no_discount','single_name',
      'previous_path','static','anchor_lr')


def aggregate(v,width):
    """v is epoch by probe by identity by block. The missing block may change with epoch."""
    z=np.sort(v,axis=-1)
    drop=z[:,:,:,:3].mean(3)
    allmean=z.mean(3)
    center=np.median(z,axis=3)
    scale=z.std(3,ddof=1)/2.
    # Two disjoint blocks per registration half. For the single-day panel these
    # are random disjoint halves, not distinct dates.
    by_day=v.reshape(*v.shape[:3],2,2)
    paired=by_day.min(4).mean(3)
    group=by_day.mean(4).min(3)
    robust=drop.min(0)
    source=np.sort(v.min(0),axis=2)[:,:,:3].mean(2)
    radius=np.sqrt(2*np.log(np.array(width)))[:,None,None]
    return np.stack((robust,drop[-1],source,z[:,:,:,1].min(0),center.min(0),
                     z[:,:,:,:2].mean(3).min(0),group.min(0),paired.min(0),
                     (allmean-scale).min(0),(allmean-radius*scale).min(0),
                     (center-.5*np.median(abs(v-center[:,:,:,None]),axis=3)).min(0),
                     allmean.min(0)),axis=2)


def measure(history,p,a,width):
    require(tuple(width)==STAGES[:len(history)] and len(width)==len(history)
            and all(v.shape==(len(p),n,4) for v,n in zip(history,width,strict=True))
            and np.all((p>=0)&(p<width[-1])) and np.all((a>=0)&(a<width[-1])),
            'Wrong probe, name or registration order')
    # Unregistered columns are absent, not zeros. For each current name, take
    # the most conservative post-arrival stage only.
    N=width[-1]
    past=np.stack([np.pad(x,((0,0),(0,N-x.shape[1]),(0,0))) for x in history])
    pieces=[]
    start=0
    for j,n in enumerate(width):
        terms=aggregate(past[j:,:,start:n,:],width[j:])
        pieces.append(terms)
        start=n
    claims=np.concatenate(pieces,axis=1)
    z=claims.max(1)
    idx=np.arange(len(p))
    prev=previous.metrics(history,p,width)[0]
    result=np.column_stack((z,claims[idx,p,0],prev[:,0],prev[:,previous.ARMS.index('static')],z[:,0]))
    return result,claims[:,:,0]


def run(path,config):
    c,rt,root=runtime(config)
    check(c)
    if path=='score':
        from .budget_score import score
        score(root,c,ARMS,PRIMARY)
        return
    require(path=='osr' and c['verifier']=='budget_stability','Wrong verifier')
    d,paths=previous.frozen(root,c)
    replay.device(c,rt,published(rt['project'],c,'scalr_pooled_run'))
    out=root/path
    out.mkdir()
    stages=previous.enroll(root,c,out,paths)
    history=[]
    for state,row,ids,table,p,a,base,ep in previous.inputs(root,c,stages,d,paths):
        history.append(table.sum(3)+np.tanh(.5*ep)[:,None,None])
        tic=perf_counter()
        first=measure([x[:1] for x in history],p[:1],a[:1],state.width)[0]
        mid=perf_counter()
        s,e=measure(history,p,a,state.width)
        row.update(B1_detector_s=mid-tic,detector_s=perf_counter()-mid)
        require(np.allclose(first,s[:1]) and np.allclose(base,s[:,ARMS.index('static')])
                and np.isfinite(s).all(),'Changed scorer or cross-query coupling')
        with (out/f"pred-{row['n']}.npz").open('xb') as f:
            np.savez(f,names=state.names,ids=ids,sid=row['sid'],support_ids=state.ids,
                     arms=ARMS,pred=p,anchor=a,scores=s,per_name=e)
    write(out/'complete.json',dict(run=c['run_id'],space=POSITION,arms=ARMS,primary=PRIMARY,packets=len(ids),
          stages=[r for _,r in stages],upstream=panel(c),base=c['block_run']))
    print('ALL_PREDICTIONS_FROZEN',flush=True)


if __name__=='__main__':
    run(*sys.argv[1:])
