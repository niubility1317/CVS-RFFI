"""Cross-fitted SCALR with the original closed scores and frozen per-name verifier."""
import argparse
from pathlib import Path
from time import perf_counter
import numpy as np

from . import scalr_trust_run as prior, scalr_continuity_run as flow, scalr_transfer_run as src
from .io import read,write,require
from .milkr.scalr_stacking import Stacking,apply
from .scalr_dual import folder,inputs
from .scalr_shared_run import context
from .scalr_paired_handoff import load
from .r42_suite_worker import _decisions


MODULE = 'experiments.pamf_phase2_practical.scalr_stack_run'
PARENT = '20261230-phase2-scalr-trust-wisig-s2026092701-r102'
BASE = (*prior.BASE,'trust_old','trust')
ALL = (*BASE,'stack_old','stack_direct','stack')


def check(cfg):
    original = read(Path(__file__).parents[2]/'configs/pamf_phase2_scalr_trust_20261230.json')
    prior.check(original)
    require(cfg['prior_weight']==PARENT==original['run_id'] and cfg['paths']==['STACK']
            and cfg['primary']=='stack' and cfg['arms']==list(ALL)
            and all(cfg[k]==original[k] for k in ('parent','parent_commit','seed','source_data',
                'open_source','reference','aligned','shots','alignment','sessions','units','gate','osr',
                'cached','recipe','prior','links','source_pair')), 'Wrong calibrated comparison')


def build(cfg,rt,cap,u,dirs,out,rule):
    states = []
    d0,d1,d2,d3,d4 = dirs
    seen,names = [],[]
    for n,sid in zip(cfg['sessions'],u['splits'],strict=True):
        tic = perf_counter()
        parent = load(d0,d1,n=n,split_id=sid,steering_dir=d2,continuity_dir=d3,trust_dir=d4)
        pair = parent.previous.previous.parent.base
        h = pair.raw.methods[-1]
        if u['scope']=='closed':
            spec = read(cap/'splits'/(sid+'.json'))
            require(spec['split_id']==sid and spec['capsule_id']==u['capsule_id']
                    and spec['k']==5 and spec['new_count']==n and spec['protocol_schema']=='p2_min_v1'
                    and spec['phase2_data_status']=='VALIDATED_ONCE','Invalid support handle')
            order = spec['registered_classes']
            ids = np.load(cap/'ids.npy',mmap_mode='r',allow_pickle=False)[spec['support_indices']]
        else:
            with np.load(cap/(sid+'.npz'),allow_pickle=False) as d:
                require(str(d['split_id'])==sid and str(d['capsule_id'])==u['capsule_id'] and
                        np.array_equal(d['y'],h.y[len(seen):]), 'Wrong open prefix')
                order,ids = names+d['names'].tolist(), seen+d['ids'].tolist()
        require(list(h.names)==order and np.array_equal(ids,h.ids) and h.fixed==rule
                and order[:6]==rt['old_classes'] and order[:len(names)]==names
                and np.array_equal(ids[:len(seen)],seen) and np.array_equal(h.y,np.repeat(np.arange(n+6),5)),
                'Changed support bank')
        seen,names = list(h.ids),order
        load_s = perf_counter()-tic
        tic = perf_counter()
        model = Stacking.fit(parent)
        elapsed = perf_counter()-tic
        path = out/f'stack-{n}.npz'
        model.save(path)
        model = Stacking.load(path,parent)
        if not n:
            anchor = model.weight.copy()
        row = dict(n=n,sid=sid,state_bytes=path.stat().st_size,load_s=load_s,fit_s=elapsed,
                   raw_coef=float(model.weight[0]),pagr_coef=float(model.weight[1]),
                   direct_coef=float(model.direct[0]),paired_weight=parent.weight)
        states.append((row,model,anchor))
        print('REGISTERED',u['rx'],n,len(seen),model.weight.tolist(),flush=True)
    return states


def reference(dirs,n,sid,names,ids):
    with np.load(dirs[1]/f'pred-{n}.npz',allow_pickle=False) as early, \
         np.load(dirs[3]/f'pred-{n}.npz',allow_pickle=False) as native, \
         np.load(dirs[4]/f'pred-{n}.npz',allow_pickle=False) as prev:
        for z in (early,native,prev):
            require(str(z['sid'])==sid and np.array_equal(z['names'],names)
                    and np.array_equal(z['ids'],ids), 'Unmatched per-packet cache')
        arr = {k+a:prev[k+a] for k in (('','old_','new_') if n else ('','old_')) for a in BASE}
        views = dict(raw=early['s_raw'],pagr=early['s_pagr'],native=native['s_native'],trust=prev['s_trust'])
        for arm,v in views.items():
            require(np.array_equal(_decisions(v,names)[0],arr[arm]),'Wrong frozen winner')
    return arr,views


def forward(cfg,rt,root,u):
    import torch
    rule = flow.angle.smoke(cfg,rt)
    cap = inputs(cfg,rt,root.parent/cfg['reference'],u)
    dirs = [folder(root.parent/cfg[k],u) for k in ('reference','cached','prior','source_pair','prior_weight')]
    out = folder(root,u)
    out.mkdir(parents=True,exist_ok=False)
    for d in dirs:
        meta = read(d/'complete.json')
        require(meta['capsule_id']==u['capsule_id'] and not meta['truth_read'] and not meta['query_fit']
                and meta['model']==cfg['aligned'], 'Wrong frozen upstream')
    states = build(cfg,rt,cap,u,dirs,out,rule)
    tic = perf_counter()
    allids = src.query_ids(cap,u,u['splits'][-1])
    lookup = {v:i for i,v in enumerate(allids)}
    features = flow.read_features(dirs[1],cap,u,allids)
    shared = perf_counter()-tic
    rows = []
    for row,model,anchor in states:
        n,sid = row['n'],row['sid']
        names = model.previous.previous.previous.parent.base.raw.methods[-1].names
        ids = src.query_ids(cap,u,sid)
        tic = perf_counter()
        arr,f = reference(dirs,n,sid,names,ids)
        r,p = f['raw'],f['pagr']
        values = dict(stack=apply(f['trust'],model.weight,r,p),
                      stack_old=apply(f['trust'],anchor,r,p),
                      stack_direct=apply(f['native'],model.direct,r))
        for key,v in values.items():
            arr[key],arr['old_'+key] = _decisions(v,names)
            if n:
                arr['new_'+key] = _decisions(v[:,6:],names[6:])[0]+6
            arr['s_'+key] = v
        row['decision_s'] = perf_counter()-tic
        i = lookup[ids[0]]
        sample = [{k:v[i:i+1] for k,v in side.items()} for side in features]
        tic = perf_counter()
        single = model.predict_one(*sample)
        row['one_s'] = perf_counter()-tic
        require(np.allclose(single['scores'],values['stack'][0],rtol=1.e-7,atol=1.e-7)
                and np.allclose(single['direct'],values['stack_direct'][0],rtol=1.e-7,atol=1.e-7),
                'One-packet prediction differs from frozen inputs')
        if u['scope']=='open':
            flow.add_verifier(cfg,root,n,ids,names,sid,arr,ALL)
        with (out/f'pred-{n}.npz').open('xb') as dest:
            np.savez(dest,ids=ids,names=names,sid=sid,**arr)
        rows.append(row)
        print('PREDICTED',u['rx'],n,len(ids),flush=True)
    write(out/'complete.json',dict(rows=rows,query_s=shared,capsule_id=u['capsule_id'],
          model=cfg['aligned'],truth_read=False,query_fit=False,peak_mib=torch.cuda.max_memory_reserved()/2**20))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('op',choices=['launch','predict','score'])
    p.add_argument('--config',required=True)
    p.add_argument('--index',type=int)
    p.add_argument('--path')
    args = p.parse_args()
    cfg,rt,root = context(args.config)
    check(cfg)
    require(Path(rt['data_root']).name==src.prev.LEGACY,'Source mismatch')
    if args.op=='launch':
        from .scalr_shared_dispatch import launch
        launch(args.config,module=MODULE,verify_rows=src.verify)
    elif args.op=='predict':
        require(args.path=='STACK' and 0<=args.index<len(cfg['units']),'Wrong dispatch')
        forward(cfg,rt,root,cfg['units'][args.index])
    else:
        from .scalr_transfer_score import score
        score(cfg,rt,root)


if __name__=='__main__':
    main()
