"""Four independent enrollment blocks and an all-support membership correction.

The closed-set decisions remain the published R148 and R120 predictions. Only
the verifier is fitted here. The reference support and an incoming identity
are never pooled before the authorized registration step.
"""
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter
import sys

import numpy as np
from scipy.special import logsumexp

from experiments.pamf_phase2_practical.io import read,write,require
from experiments.pamf_phase2_practical.scalr_pilot import runtime
from .budget_interface import FIRST,POSITION,R97,STAGES,check,original,panel,published,support
from . import aligned_pagr as front,prepared_osr as fast, joint_history_verifier as history
from . import budget_replay as replay,budget_episode as episode

PRIMARY='block_corrected'
ARMS=(PRIMARY,'blocks','original_block','first_corrected','median_corrected','soft_corrected',
      'identity_free','least_spread','no_history','history_only','episode','anchor_lr')
CONTROL='20261230-phase2-osr-budget-wisig-s2026092701-r250'


def block_ids(devices,b):
    require(devices>0 and b in range(4),'Expected four equal disjoint blocks')
    return np.arange(devices*20).reshape(devices,20)[:,5*b:5*b+5].ravel()


def calibrate(x,e):
    """R220 rules, with the list of actually enrolled prefixes supplied by this panel."""
    guard=history.guard
    match=history.match
    states,refs,heads,trials=[],[],[],[]
    for i,n in enumerate(STAGES):
        if n>len(x):
            break
        values=x[:n]
        error=e[:n]
        (center,w),_=guard.weights(*guard.training(values,error),n)
        states.append((n,guard.gallery(values,error),center,w))
        if i:
            base=STAGES[i-1]
            _,block=match.episode(x,e,base,n)
            trials.append(block)
            heads.append(tuple(match.estimate(trials,**args)[0] for args in
                         ({},{'privileged':True},{'full':True})))
        ref,_=match.episode(x,e,n,n)
        refs.append(ref)
    return states,refs,heads


def load_block(folder,n):
    base=front.Bank.load(folder/f'base-{n}.npz',folder/f'plane-{n}.npz')
    with np.load(folder/f'clock-{n}.npz',allow_pickle=False) as f:
        require(tuple(f['names'])==base.names and tuple(f['ids'])==base.ids
                and tuple(f['stages'])==STAGES[:STAGES.index(n)+1] and str(f['space'])==front.INPUT,
                'Mismatched time or support in block state')
        x,e=f['x'],f['e']
    return fast.Prepared(base,space=front.INPUT),calibrate(x,e)


def fit_block(root,b,params):
    """Consume enrollment-only deltas. This worker exits before query inference."""
    dest=root/f'block-{b}'
    dest.mkdir()
    rows=[]
    base=front.Bank()
    xs=[]
    errors=[]
    for n in STAGES:
        t=perf_counter()
        with np.load(root/f'enrollment-{n}.npz',allow_pickle=False) as f:
            names=f['names'].tolist()
            ix=block_ids(len(names),b)
            ids=f['ids'][ix].tolist()
            feature,fields,measurement=[f[k][ix] for k in ('f','h','x')]
        base.register(feature,fields,names,ids,space=front.INPUT,params=params if not base.names else None)
        values,noise=history.measure(measurement)
        xs.append(values.reshape(len(names),5,-1))
        errors.append(noise.reshape(len(names),5,-1))
        base.save_pair(dest/f'base-{n}.npz',dest/f'plane-{n}.npz')
        with (dest/f'clock-{n}.npz').open('xb') as stream:
            np.savez(stream,x=np.concatenate(xs),e=np.concatenate(errors),names=base.names,ids=base.ids,
                     stages=STAGES[:STAGES.index(n)+1],space=front.INPUT)
        # Freeze the calibration now and store the compact sufficient enrollment values.
        current=calibrate(np.concatenate(xs),np.concatenate(errors))
        require(current[0][-1][0]==len(base.names)==n and len(base.ids)==5*n,'Incomplete prefix')
        rows.append(dict(n=n,fit_s=perf_counter()-t,
                    state_bytes=sum((dest/f'{k}-{n}.npz').stat().st_size for k in ('base','plane','clock'))))
        print('BLOCK_FROZEN',b,n,rows[-1]['fit_s'],flush=True)
    write(dest/'registration.json',rows)
    return rows


def score_block(bank,model,f,h,x):
    raw=bank.locked_scores(f,h,space=front.INPUT)
    term=history.scores(model,*history.measure(x))[:,:,history.METHODS.index('paired')]
    return np.stack((raw,np.tanh(.5*term)),axis=-1)


def predict_block(root,b,*,source=None):
    dest=root/f'block-{b}'
    observed=root if source is None else source
    with np.load(observed/'blind_observations.npz',allow_pickle=False) as f:
        values=[f[k] for k in ('f','h','x')]
        ids=f['ids']
    rows=[]
    for n in STAGES:
        bank,model=load_block(dest,n)
        t=perf_counter()
        one=score_block(bank,model,*(v[:1] for v in values))
        latency=perf_counter()-t
        t=perf_counter()
        result=np.concatenate([score_block(bank,model,*(v[i:i+64] for v in values))
                               for i in range(0,len(ids),64)])
        require(result.shape==(len(ids),n,2) and np.isfinite(result).all() and
                np.allclose(one,result[:1],rtol=1.e-5,atol=2.e-6),'Cross-packet dependence or stale history')
        elapsed=perf_counter()-t
        with (dest/f'claims-{n}.npz').open('xb') as stream:
            np.savez(stream,ids=ids,names=bank.names,registered=bank.ids,terms=result)
        rows.append(dict(n=n,score_s=elapsed,B1_s=latency))
        print('BLOCK_PREDICTED',b,n,elapsed,flush=True)
    write(dest/'inference.json',rows)
    return rows


def mixture(components,proposal,episode_score,anchor):
    """No roster-wide relabeling. proposal is exactly the upstream current name."""
    count,n,blocks,d=components.shape
    require(blocks==4 and d==2 and proposal.shape==(count,) and
            episode_score.shape==(count,) and np.all((proposal>=0)&(proposal<n))
            and anchor.shape==(count,) and np.all((anchor>=0)&(anchor<n)),
            'Wrong per-packet name or membership shape')
    table=components.sum(3)
    chosen=table[np.arange(count),proposal]
    original=chosen[:,0]
    avg=chosen.mean(1)
    correction=np.tanh(.5*episode_score)
    margin=avg+correction
    combined=table.mean(2)
    raw,extra=components[np.arange(count),proposal].mean(1).T
    return np.column_stack((margin,avg,original,original+correction,
        np.median(chosen,axis=1)+correction,logsumexp(chosen,axis=1)-np.log(4.)+correction,
        combined.max(1)+correction,margin-chosen.std(1)/2,raw+correction,extra+correction,
        episode_score,combined[np.arange(count),anchor]+correction)),combined

def at_stage(paths,snapshot,n,ids):
    sources=[]
    for b,dest in enumerate(paths):
        with np.load(dest/f'claims-{n}.npz',allow_pickle=False) as f:
            expected=np.array(snapshot.ids)[block_ids(n,b)]
            require(np.array_equal(f['ids'],ids) and np.array_equal(f['registered'],expected)
                    and tuple(f['names'])==snapshot.names,'Wrong block ordering or registration')
            sources.append(f['terms'])
    return np.stack(sources,axis=2)


def predict_stage(out,d,paths,snapshot,row,ids,features,views):
    n=row['n']
    components=at_stage(paths,snapshot,n,ids)
    with np.load(d/f'pred-{n}.npz',allow_pickle=False) as f:
        require(np.array_equal(f['ids'],ids) and tuple(f['names'])==snapshot.names and
                tuple(f['support_ids'])==snapshot.ids and str(f['sid'])==row['sid'],'Wrong blind R148 state')
        proposal,closed,anchor=f['upstream'],f['pred'],f['anchor']
    def rejection(part):
        v=views(*(replay.take(f,part) for f in features))
        g=episode.evidence(v,snapshot.gallery).reshape(len(v[0]),n,20,-1)
        return episode.apply(episode.fields(g)[0],snapshot.parameters[0])
    tick=perf_counter()
    sample=rejection(slice(0,1))
    t=perf_counter()
    score=np.concatenate([rejection(slice(i,i+96)) for i in range(0,len(ids),96)])
    scores,mean=mixture(components,closed,score,anchor)
    require(np.isfinite(proposal).all() and np.allclose(sample,score[:1]) and np.isfinite(scores).all(),
            'Inconsistent membership')
    row['B1_detector_s']=t-tick+sum(read(p/'inference.json')[STAGES.index(n)]['B1_s'] for p in paths)
    row['detector_s']=perf_counter()-t+sum(read(p/'inference.json')[STAGES.index(n)]['score_s'] for p in paths)
    row['detector_bytes']+=sum(read(p/'registration.json')[STAGES.index(n)]['state_bytes'] for p in paths)
    with (out/f'pred-{n}.npz').open('xb') as f:
        np.savez(f,ids=ids,names=snapshot.names,arms=ARMS,pred=closed,anchor=anchor,scores=scores,
                 per_name=mean,support_ids=snapshot.ids,sid=row['sid'],episode_score=score)
    print('PREDICTED',n,len(ids),row['detector_s'],flush=True)


def block_paths(c,root):
    require(c['verifier']=='budget_blocks','Unknown verifier')
    out=root/'osr'
    shared=c.get('shared_blocks_from')
    if panel(c)==FIRST:
        require(shared is None and c['run_id']==CONTROL,'Wrong first-panel state')
        return [out/f'block-{b}' for b in range(4)],list(range(4))
    require(shared==CONTROL,'Use the exact matched first two blocks')
    prev=root.parent/shared/'osr'
    meta=read(prev/'complete.json')
    require(meta['run']==shared and meta['primary']==PRIMARY and meta['space']==POSITION and
            meta['upstream']==FIRST,'Incomplete prefix replay')
    return [(prev if b<2 else out)/f'block-{b}' for b in range(4)],[2,3]


def run(path,config):
    c,rt,root=runtime(config)
    check(c)
    if path=='score':
        from .budget_score import score
        score(root,c,ARMS,PRIMARY)
        return
    require(path=='osr' and c['axis_ref']=='20261226-phase2-osr-continual-wisig-s2026092701-r47'
            and c['source_bank']=='20261029-phase3-star-representation-s2026092701-r01'
            and c['pair_seed']==2026122618,'Unmatched frozen OSR basis')
    paths,blocks=block_paths(c,root)
    d=replay.reference_state(c,root)
    api=published(rt['project'],c,'scalr_pooled_run')
    views=api.protected.views
    params=front.basis(root,c)
    _,_,_,joint=front.frontend(c,rt,raw_adapter=history.encode,share_raw=True)
    print('PGT2_SMOKE_PASS',c['recovery_run'],flush=True)
    out=root/path
    out.mkdir()
    states=replay.enroll(c,root,d,views,episode,out)
    for n,sid,names,ids,y,x in support(root.parent,c):
        f,h,native=joint(x)
        with (out/f'enrollment-{n}.npz').open('xb') as s:
            np.savez(s,names=names,ids=ids,f=f,h=h,x=native)
    with ProcessPoolExecutor(max_workers=len(blocks),mp_context=get_context('spawn')) as workers:
        fit=[workers.submit(fit_block,out,b,params) for b in blocks]
        for job in fit:
            job.result()
        for snapshot,row in states:
            n=row['n']
            for b,folder in enumerate(paths):
                with np.load(folder/f'clock-{n}.npz',allow_pickle=False) as g:
                    require(tuple(g['names'])==snapshot.names and
                            np.array_equal(g['ids'],np.array(snapshot.ids)[block_ids(n,b)]),
                            'Stale block before prediction')
        print('ALL_BLOCKS_FROZEN',blocks,flush=True)
        ids,features=replay.observations(root,d,states[-1][0].ids)
        tick=perf_counter()
        f,h,native=joint(features[0]['observed_iq'])
        feature_s=perf_counter()-tick
        with (out/'blind_observations.npz').open('xb') as s:
            np.savez(s,ids=ids,f=f,h=h,x=native)
        infer=[workers.submit(predict_block,out,b) for b in blocks]
        for job in infer:
            job.result()
    for snapshot,row in states:
        predict_stage(out,d,paths,snapshot,row,ids,features,views)
    write(out/'complete.json',dict(run=c['run_id'],space=POSITION,arms=ARMS,primary=PRIMARY,
          packets=len(ids),stages=[row for _,row in states],upstream=panel(c),
          paths=[str(p) for p in paths],new_blocks=blocks,feature_s=feature_s))
    print('ALL_PREDICTIONS_FROZEN',flush=True)


if __name__=='__main__':
    run(*sys.argv[1:])
