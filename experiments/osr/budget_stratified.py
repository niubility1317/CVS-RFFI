"""Stratify independent support blocks, without changing classifications or the registration budget."""
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from time import perf_counter
import sys

import numpy as np
from experiments.pamf_phase2_practical.io import read,write,require
from experiments.pamf_phase2_practical.scalr_pilot import runtime
from . import budget_temporal as previous,budget_blocks as blocks,budget_replay as replay
from .budget_robust import quality
from .budget_interface import STAGES,POSITION,panel,published,check,support
from .budget_stability import measure,ARMS as CONTROLS

PRIMARY='stratified_bag'
ARMS=(PRIMARY,'stratified','original','new_mean','flat_bag','agreement','either','after_mean',
      'new_se','se_bag','after_floor','paired_vote','two_min','median_bag','named_bag','anchor_lr')


def order(noise,offset,two_days):
    """Snake allocation in quality order, with rotating 3+2 records from the two dates."""
    require(noise.ndim==1 and len(noise)%20==0 and np.isfinite(noise).all(),'Incomplete quality profile')
    groups=[]
    width=10 if two_days else 20
    for k,row in enumerate(noise.reshape(-1,20)):
        bins=[[] for _ in range(4)]
        for j,day in enumerate(row.reshape(-1,width)):
            for rank,index in enumerate(np.argsort(day,kind='stable')):
                b=rank%4 if (rank//4)%2==0 else 3-rank%4
                bins[(b+offset+k+2*j)%4].append(index+j*width+20*k)
        require(all(len(values)==5 for values in bins),'Unbalanced day blocks')
        groups.extend(bins)
    ids=np.asarray(groups).ravel()
    require(np.array_equal(np.sort(ids),np.arange(len(noise))) and
            np.array_equal(ids//20,np.arange(len(noise))//20),'Registration identity changed')
    return ids


def reassign(root,c,out,source,states):
    all_ids=[]
    revised=[]
    start=0
    for (n,sid,names,ids,y,x),(original,row) in zip(support(root.parent,c),states,strict=True):
        noise=quality(x)
        index=order(noise,start,'dates' in c)
        with np.load(source/f'enrollment-{n}.npz',allow_pickle=False) as f:
            require(f['names'].tolist()==names and np.array_equal(f['ids'],ids) and
                    np.array_equal(f['x'][:,-512:],x.reshape(len(ids),512)),'Different physical input')
            with (out/f'enrollment-{n}.npz').open('xb') as dst:
                np.savez(dst,names=names,ids=ids[index],**{k:f[k][index] for k in ('f','h','x')})
        all_ids+=ids[index].tolist()
        require(set(all_ids)==set(original.ids) and len(all_ids)==len(original.ids),'Wrong remapping')
        snap=previous.Snapshot(original.names,tuple(all_ids),original.width)
        revised.append(snap)
        def imbalance(q):
            return float(q.reshape(-1,4,5).mean(2).std(1).mean())
        row.update(old_quality_sd=imbalance(noise),new_quality_sd=imbalance(noise[index]))
        start=n
    return revised


def mixture(before,after,p,a,width):
    left,u=measure(before,p,a,width)
    right,v=measure(after,p,a,width)
    n=len(p)
    row=np.arange(n)
    def col(x,k):
        return x[:,CONTROLS.index(k)]
    both=(u+v)/2.
    flat=(before[-1].mean(2)+after[-1].mean(2))*.5
    top=both.max(1)
    starts=(0,)+tuple(width[:-1])
    def merged(method):
        result=[]
        for j,(lo,hi) in enumerate(zip(starts,width,strict=True)):
            values=[method(x[:,lo:hi],y[:,lo:hi]) for x,y in zip(before[j:],after[j:],strict=True)]
            result.append(np.stack(values).min(0))
        return np.concatenate(result,axis=1).max(1)
    def lower(x):
        return x.mean(2)-x.std(2,ddof=1)*.5
    def vote(x):
        return x.reshape(len(x),x.shape[1],2,2).min(3).mean(2)
    def pair(f):
        return merged(lambda x,y:.5*(f(x)+f(y)))
    out=np.column_stack((top,right[:,0],left[:,0],after[-1].mean(2).max(1),
            flat.max(1),np.minimum(u,v).max(1),np.maximum(u,v).max(1),
            .5*(left[:,0]+right[:,0]),col(right,'student'),pair(lower),
            merged(lambda x,y:.5*(x.mean(2)+y.mean(2))),pair(vote),
            pair(lambda x:np.sort(x,axis=2)[:,:,:2].mean(2)),pair(lambda x:np.median(x,axis=2)),
            both[row,p],top))
    require(np.isfinite(out).all() and len(out)==n,'Invalid joint readout')
    return out,both

def run(path,config):
    c,rt,root=runtime(config)
    check(c)
    if path=='score':
        from .budget_score import score
        score(root,c,ARMS,PRIMARY)
        return
    require(path=='osr' and c['verifier']=='budget_stratified'
            and c['axis_ref']=='20261226-phase2-osr-continual-wisig-s2026092701-r47'
            and c['source_bank']=='20261029-phase3-star-representation-s2026092701-r01'
            and c['pair_seed']==2026122618,'Wrong basis')
    parent,oldpaths=previous.frozen(root,c)
    replay.device(c,rt,published(rt['project'],c,'scalr_pooled_run'))
    params=blocks.front.basis(root,c)
    out=root/path
    out.mkdir()
    current=previous.enroll(root,c,out,oldpaths)
    revised=reassign(root,c,out,parent,current)
    paths=[out/f'block-{i}' for i in range(4)]
    start=perf_counter()
    with ProcessPoolExecutor(max_workers=4,mp_context=get_context('spawn')) as pool:
        jobs=[pool.submit(blocks.fit_block,out,i,params) for i in range(4)]
        for task in jobs:
            task.result()
        for b,folder in enumerate(paths):
            for state in revised:
                n=len(state.names)
                with np.load(folder/f'clock-{n}.npz',allow_pickle=False) as saved:
                    require(tuple(saved['names'])==state.names and
                            np.array_equal(saved['ids'],np.asarray(state.ids)[blocks.block_ids(n,b)]),
                            'Unexpected remapped registration')
        fit_s=perf_counter()-start
        print('PARTITIONS_FROZEN',fit_s,flush=True)
        jobs=[pool.submit(blocks.predict_block,out,i,source=parent) for i in range(4)]
        for task in jobs:
            task.result()
    before=[]
    after=[]
    for new,original in zip(revised,previous.inputs(root,c,current,parent,oldpaths),strict=True):
        stage,row,ids,table,p,a,base,ep=original
        n=row['n']
        extra=blocks.at_stage(paths,new,n,ids)
        before.append(table.sum(3)+np.tanh(.5*ep)[:,None,None])
        after.append(extra.sum(3)+np.tanh(.5*ep)[:,None,None])
        tick=perf_counter()
        first=mixture([v[:1] for v in before],[v[:1] for v in after],p[:1],a[:1],stage.width)[0]
        mid=perf_counter()
        values,claims=mixture(before,after,p,a,stage.width)
        row['fusion_s']=perf_counter()-mid
        k=STAGES.index(n)
        row['B1_detector_s']=mid-tick+sum(read(t/'inference.json')[k]['B1_s'] for t in paths)
        row['detector_s']=row['fusion_s']+sum(read(t/'inference.json')[k]['score_s'] for t in paths)
        row['detector_bytes']+=sum(read(t/'registration.json')[k]['state_bytes'] for t in paths)
        require(np.allclose(first,values[:1]) and np.allclose(before[-1][np.arange(len(p)),p].mean(1),base),
                'Wrong original packet ordering')
        with (out/f'pred-{n}.npz').open('xb') as f:
            np.savez(f,names=stage.names,ids=ids,sid=row['sid'],support_ids=stage.ids,arms=ARMS,
                     pred=p,anchor=a,scores=values,per_name=claims)
    write(out/'complete.json',dict(run=c['run_id'],space=POSITION,arms=ARMS,primary=PRIMARY,
          packets=len(ids),stages=[r for _,r in current],upstream=panel(c),base=c['block_run'],
          balanced_paths=[str(p) for p in paths],fit_s=fit_s))
    print('ALL_PREDICTIONS_FROZEN',flush=True)


if __name__=='__main__':
    run(*sys.argv[1:])
