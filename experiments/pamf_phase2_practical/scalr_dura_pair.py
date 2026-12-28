"""Paired R88 on time-aligned observations, with and without the frozen DURA v1."""
import argparse
from pathlib import Path
import os
import subprocess
import sys
from time import perf_counter

import numpy as np

from .io import read,write,require
from .episodic_experiment import split_rows
from .episodic_io import load_task
from .milkr import scalr_renew
from .milkr.prior_fusion import head_columns
from .scalr_registration import Registration
from .scalr_pilot import _freeze
from .scalr_shared_run import context, mapping, task_dir, bindings
from .r42_suite_worker import _decisions

MODULE='experiments.pamf_phase2_practical.scalr_dura_pair'


def check(cfg):
    require(cfg['solver']=='r88_dura_pair' and cfg['seed']==2026092701 and cfg['shots']==5 and
            cfg['paths']==['PAIR'] and cfg['arms']==['S0Q0','S1Q1'] and cfg['sessions']==[0,5,10,20] and
            cfg['alignment']==dict(version='wisig-residual-24-v1',fs_hz=25000000,common_delay=24,
                                   upstream_removed=0,window=[24,280]) and
            [(u['pool'],u['episode'],u['rx']) for u in cfg['units']]==
            [('P01','MIX03','1-1'),('P01','MIX03','14-7')],'Wrong paired matrix')


def bind(cfg,rt,root,u):
    cap,cid=bindings(cfg,dict(rt,data_root=str(root)),u)
    require(read(cap/'manifest.json')['alignment']==cfg['alignment'],'Missing delay compensation')
    return cap,cid


def scores(state,f):
    banks=tuple(zip(state.waves,state.policies,state.corrections,strict=True))
    ops=tuple(zip(banks,state.frontiers,strict=True))
    return scalr_renew.infer(state.methods,ops,f,only='neighbor',primary='neighbor')[0]['neighbor']


def predict_arm(cfg,rt,root,u,path,reader,bridge,rule,engine):
    require((path=='S1Q1')==(engine is not None) and path in cfg['arms'],'Wrong IQ route')
    run_mapped(cfg,rt,root,u,path,reader,bridge,rule,engine,bind,mapping)


def run_mapped(cfg,rt,root,u,path,reader,bridge,rule,engine,bind,encode):
    """One route per registered prefix. The same input adapter maps support and queries."""
    out=task_dir(root,path,u)
    out.mkdir(parents=True,exist_ok=False)
    cap,cid=bind(cfg,rt,root,u)
    classes=read(rt['source_contract'])['classes']
    cut=0
    states=[]
    rows=[]
    for n,sid in zip(cfg['sessions'],u['splits'],strict=True):
        task=load_task(cap,sid,stage='C' if n else 'B')
        s=task['split']
        names=s['registered_classes']
        require(s['new_count']==n and s['k']==5 and s['receiver']==u['rx'] and
                (not cut or (s['support_indices'][:cut]==prev['support_indices'] and
                names[:cut//5]==prev['registered_classes'])),'Wrong physical prefix')
        if not n:
            columns=head_columns(classes,names)
        tic=perf_counter()
        f=encode(reader,bridge,engine,columns,task['support_x'][cut:],5,include_wave=True)
        feature_s=perf_counter()-tic
        args=names[cut//5:],f,task['support_y'][cut:],task['support_ids'][cut:]
        v=path+'/'+sid
        tic=perf_counter()
        state=(states[-1].append(*args,version=v) if n else Registration.start(
               *args,path=path,version=v,fixed=rule,readout='neighbor'))
        fit_s=perf_counter()-tic
        if n:
            state.policies[-1].save(out/f'resample-{n}.npz')
            state.corrections[-1].save(out/f'pressure-{n}.npz')
        state.methods[-1].save(out/f'local-{n}.npz')
        state.waves[-1].save(out/f'wave-{n}.npz')
        state.frontiers[-1].save(out/f'neighbor-{n}.npz')
        states.append(state)
        rows.append(dict(n=n,split_id=sid,feature_s=feature_s,fit_s=fit_s))
        cut=len(s['support_indices'])
        prev=s
        print('REGISTERED',u['rx'],path,n,cut,flush=True)
    # Extract per-record features once. Each prefix sees just its own query complement.
    terminal=split_rows(cap,s)
    pos=np.full(task['manifest']['received_count'],-1,np.int64)
    pos[terminal]=np.arange(len(terminal))
    tic=perf_counter()
    features=encode(reader,bridge,engine,columns,task['query_x'],rt['batch_size'],include_wave=True)
    query_s=perf_counter()-tic
    print('FEATURES',u['rx'],path,len(terminal),flush=True)
    for state,row in zip(states,rows,strict=True):
        n=row['n']
        spec=read(cap/'splits'/(row['split_id']+'.json'))
        q=split_rows(cap,spec)
        require((pos[q]>=0).all() and len(q)==spec['query_count'],'Missing query')
        parts=[]
        tic=perf_counter()
        for i in range(0,len(q),rt['decision_batch']):
            take=pos[q[i:i+rt['decision_batch']]]
            mapped={key:values[take] for key,values in features.items()}
            value=scores(state,mapped)
            if not i:
                one=state.predict_one({k:v[:1] for k,v in mapped.items()})
                require(np.allclose(one['scores'],value[0],atol=1e-8,rtol=0),'Non-independent decision')
            parts.append(value)
        row['decision_s']=perf_counter()-tic
        pred,restricted=_decisions(np.concatenate(parts),spec['registered_classes'])
        with (out/f'pred-{n}.npz').open('xb') as stream:
            np.savez_compressed(stream,query_indices=q,predicted_indices=pred,old_restricted_indices=restricted)
        print('PREDICTED',u['rx'],path,n,len(q),flush=True)
    write(out/'complete.json',dict(path=path,capsule_id=cid,seed=cfg['seed'],rows=rows,query_feature_s=query_s,
                                 truth_read=False,query_fit=False))


def predict(config,cfg,rt,root,index):
    import torch
    reader,bridge,rule=_freeze(cfg,rt)
    from .features import load_G
    engine=load_G(rt,'cuda:0')
    probe=np.random.default_rng(0).normal(size=(2,2,256)).astype(np.float32)
    f=mapping(reader,bridge,engine,list(range(6)),probe,2,include_wave=True)
    require(all(np.isfinite(x).all() for x in f.values()),'DURA probe failed')
    print('DURA_SMOKE_PASS',index,flush=True)
    models=[reader,engine.pipeline.model]
    frozen=[[v.clone() for v in m.state_dict().values()] for m in models]
    subprocess.run([sys.executable,'-u','-m',MODULE,'build','--config',config,'--index',str(index)],
                   env=dict(os.environ,CUDA_VISIBLE_DEVICES=''),check=True)
    for path in cfg['arms']:
        predict_arm(cfg,rt,root,cfg['units'][index],path,reader,bridge,rule,engine if path=='S1Q1' else None)
    for m,tensors in zip(models,frozen,strict=True):
        require(all(torch.equal(a,b) for a,b in zip(m.state_dict().values(),tensors,strict=True)),'Model changed')


def verify(cfg,rt,root,*,bind=bind):
    for u in cfg['units']:
        cap,cid=bind(cfg,rt,root,u)
        for path in cfg['arms']:
            out=task_dir(root,path,u)
            d=read(out/'complete.json')
            require(d['path']==path and d['capsule_id']==cid and d['seed']==cfg['seed']
                    and not d['truth_read'] and not d['query_fit'],'Wrong output')
            for r,n,sid in zip(d['rows'],cfg['sessions'],u['splits'],strict=True):
                require(r['split_id']==sid and r['n']==n,'Different row')
                q=split_rows(cap,read(cap/'splits'/(sid+'.json')))
                with np.load(out/f'pred-{n}.npz',allow_pickle=False) as z:
                    require(np.array_equal(q,z['query_indices']) and z['predicted_indices'].shape==q.shape
                            and z['old_restricted_indices'].shape==q.shape,'Mismatched predictions')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('op',choices=['launch','predict','score','build'])
    parser.add_argument('--config',required=True)
    parser.add_argument('--index',type=int)
    parser.add_argument('--path')
    args=parser.parse_args()
    cfg,rt,root=context(args.config)
    check(cfg)
    require(Path(rt['data_root']).name==cfg['source_data'],'Wrong data parent')
    if args.op=='launch':
        from .scalr_shared_dispatch import launch
        launch(args.config,module=MODULE,verify_rows=verify)
    elif args.op=='build':
        from .scalr_aligned_data import build
        build(cfg,rt,root,cfg['units'][args.index])
    elif args.op=='predict':
        require(args.path=='PAIR','Both arms required')
        predict(args.config,cfg,rt,root,args.index)
    else:
        from .scalr_dura_score import score
        score(cfg,rt,root)


if __name__=='__main__':
    main()
