"""Matched single-packet timing on the unchanged R120 five-stage K5/K10/K20 registrations."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from .io import read,write,require
from . import scalr_pooled_run as parent
from .milkr.scalr_shared_budget import SharedBudget,PreparedBudget,SESSIONS
from .scalr_shared_run import context
from .r42_suite_worker import _decisions

MODULE='experiments.pamf_phase2_practical.scalr_ready_budget'
FIELDS=dict(pooled='scores',pooled_direct='direct',raw='raw',pagr='restored')


def check(cfg):
    base=read(Path(__file__).parents[2]/'configs/pamf_phase2_scalr_pooled_budget_20261230.json')
    parent.check(base)
    require(cfg['run_id']!=base['run_id'] and cfg==dict(base,run_id=cfg['run_id'],
            solver='ready_budget',paths=['READY'],unit_counts=[8,8,8,8,64],sampler_seed=20261230,
            arms=list(FIELDS),source=base['run_id'],units=[u for u in base['units'] if u['k']>1]),
            'Changed timing panel or input contract')


def indices(cfg,old,spec,i):
    all_ids=parent.query(old,spec)
    rng=np.random.default_rng([cfg['sampler_seed'],i])
    return np.sort(rng.choice(all_ids,size=cfg['unit_counts'][i],replace=False))


def compare(first,second):
    require(first['classes']==second['classes'] and first['coordinate_version']==second['coordinate_version'],
            'Different registered coordinates')
    result=dict(rank_changed=int(first['candidate_order']!=second['candidate_order']))
    keys=[*FIELDS.values(),'margin']
    if first['group_margin'] is not None:
        keys.append('group_margin')
    result['max_error']=max(float(np.max(abs(np.asarray(first[k])-second[k]))) for k in keys)
    result['allclose']=int(all(np.allclose(first[k],second[k],rtol=1.e-7,atol=1.e-7) for k in keys))
    for label,field in FIELDS.items():
        for prefix,out in [('ref_',first),('',second)]:
            result[prefix+label]=int(_decisions(out[field][None],first['classes'])[0][0])
    return result


def measure(state,fast,device,iq,index):
    start=perf_counter()
    a,b=parent.dual.mapped(*device,iq[None],1)
    front=perf_counter()-start
    results={}
    timing={}
    for label,obj in ([('ref',state),('fast',fast)] if index%2==0 else [('fast',fast),('ref',state)]):
        start=perf_counter()
        results[label]=obj.predict_one(a,b)
        timing[label]=perf_counter()-start
    return dict(front=front,**timing,**compare(results['ref'],results['fast']))


def predict(cfg,rt,root,u):
    import torch
    reader,bridge,rule=parent.dual._freeze(cfg,rt)
    net=parent.dual.load_pgt2(cfg,rt,'cuda:0',aligned_run=cfg['aligned'])
    columns=parent.head_columns(read(rt['source_contract'])['classes'],rt['old_classes'])
    device=(reader,bridge,net,columns)
    probe=np.random.default_rng(3).normal(size=(1,2,256)).astype(np.float32)
    sample=parent.dual.mapped(*device,probe,1)
    require(all(np.isfinite(v).all() for side in sample for v in side.values()),'Invalid readout')
    print('PGT2_SMOKE_PASS',u['rx'],u['k'],flush=True)
    cap,old=parent.task(cfg,rt,root,u)
    directory=parent.leaf(root.parent/cfg['source'],u)
    prev=read(directory/'complete.json')
    require(not prev['query_fit'] and not prev['truth_read'] and prev['seed']==cfg['seed']
            and prev['model']==cfg['aligned'] and prev['capsule_id']==u['capsule_id']
            and prev['k']==u['k'],'Wrong paired enrollment')
    dest=parent.leaf(root,u)
    dest.mkdir(parents=True,exist_ok=False)
    start=perf_counter()
    state=SharedBudget.load(directory,20,u['splits'])
    loading=perf_counter()-start
    stages=[]
    while state is not None:
        stages.append(state)
        state=state.previous
    staged=[]
    for i,(state,n) in enumerate(zip(reversed(stages),SESSIONS,strict=True)):
        spec,names,_,ids,_=parent.stage(cap,old,u,i)
        require(state.names==names and tuple(ids)==state.ids and state.k==u['k'] and state.rule==rule
                and state.sid==spec['split_id'] and list(names[:6])==rt['old_classes'],'Mismatched registration')
        t=perf_counter()
        fast=PreparedBudget.prepare(state)
        elapsed=perf_counter()-t
        staged.append((state,fast,spec,dict(n=n,sid=state.sid,prep_s=elapsed,projection_bytes=fast.projection_bytes)))
        print('PREPARED',u['rx'],u['k'],n,fast.projection_bytes,flush=True)
    received=np.load(cap/'received.npy',mmap_mode='r',allow_pickle=False)
    rows=[]
    for i,(state,fast,spec,row) in enumerate(staged):
        ids=indices(cfg,old,spec,i)
        output=[measure(state,fast,device,received[idx].copy(),j) for j,idx in enumerate(ids)]
        with (dest/('pred-'+str(row['n'])+'.npz')).open('xb') as f:
            np.savez_compressed(f,ids=ids,names=state.names,sid=state.sid,
                                **{k:np.asarray([r[k] for r in output]) for k in output[0]})
        rows.append(dict(row,count=len(ids)))
        print('PREDICTED',u['rx'],u['k'],row['n'],len(ids),flush=True)
    write(dest/'complete.json',dict(status='BLIND',load_s=loading,rows=rows,truth_read=False,
          query_fit=False,capsule_id=u['capsule_id'],model=cfg['aligned'],k=u['k'],seed=cfg['seed'],
          peak_mib=torch.cuda.max_memory_reserved()/2**20))


def verify(cfg,rt,root):
    for u in cfg['units']:
        cap,old=parent.task(cfg,rt,root,u)
        directory=parent.leaf(root,u)
        meta=read(directory/'complete.json')
        require(not meta['truth_read'] and not meta['query_fit'] and meta['status']=='BLIND'
                and meta['capsule_id']==u['capsule_id'] and meta['k']==u['k'],'Invalid timing output')
        for i,(r,n) in enumerate(zip(meta['rows'],SESSIONS,strict=True)):
            spec,names,*_=parent.stage(cap,old,u,i)
            ids=indices(cfg,old,spec,i)
            with np.load(directory/f'pred-{n}.npz',allow_pickle=False) as f:
                require(np.array_equal(f['ids'],ids) and tuple(f['names'])==names
                        and r['count']==len(ids) and r['n']==n and str(f['sid'])==spec['split_id']==r['sid'],
                        'Mismatched measurements')
                for key in FIELDS:
                    for prefix in ('ref_',''):
                        a=f[prefix+key]
                        require(a.shape==ids.shape and np.all((a>=0)&(a<6+n)),'Wrong class index')
                for key in ('front','fast','ref','max_error','allclose','rank_changed'):
                    require(f[key].shape==ids.shape and np.isfinite(f[key]).all(),'Invalid packet readings')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('op',choices=['launch','predict','score'])
    parser.add_argument('--config',required=True)
    parser.add_argument('--index',type=int)
    parser.add_argument('--path')
    args=parser.parse_args()
    cfg,rt,root=context(args.config)
    check(cfg)
    if args.op=='launch':
        from .scalr_shared_dispatch import launch
        launch(args.config,module=MODULE,verify_rows=verify,native_queue=True)
    elif args.op=='predict':
        require(args.path=='READY' and 0<=args.index<len(cfg['units']),'Wrong timing row')
        predict(cfg,rt,root,cfg['units'][args.index])
    else:
        from .scalr_ready_score import score
        score(cfg,rt,root)


if __name__=='__main__':
    main()
