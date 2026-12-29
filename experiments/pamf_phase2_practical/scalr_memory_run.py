"""R104: a bounded comparison to the previous frozen support prefix."""
import argparse
from pathlib import Path
from time import perf_counter
import numpy as np

from . import scalr_stack_run as source, scalr_continuity_run as flow, scalr_transfer_run as src
from .io import read, write, require
from .milkr.scalr_memory import Memory
from .scalr_dual import folder,inputs
from .scalr_shared_run import context
from .scalr_paired_handoff import load
from .r42_suite_worker import _decisions


MODULE = 'experiments.pamf_phase2_practical.scalr_memory_run'
PARENT = '20261230-phase2-scalr-stack-wisig-s2026092701-r103'
BASE = source.ALL
ALL = (*BASE,'mem_both','mem_wide','mem_direct','memory')


def check(cfg):
    ref = read(Path(__file__).parents[2]/'configs/pamf_phase2_scalr_stack_20261230.json')
    source.check(ref)
    require(cfg['calibration']==PARENT==ref['run_id'] and cfg['paths']==['MEMORY']
            and cfg['arms']==list(ALL) and cfg['primary']=='memory' and
            all(cfg[k]==ref[k] for k in ('parent','parent_commit','seed','source_data','open_source',
                'reference','aligned','shots','alignment','sessions','units','gate','osr','cached',
                'recipe','prior','links','source_pair','prior_weight')), 'Wrong historical calibration')


def build(cfg,rt,cap,u,dirs,out,rule):
    states,names,seen = [],[],[]
    d0,d1,d2,d3,d4,d5 = dirs
    for n,sid in zip(cfg['sessions'],u['splits'],strict=True):
        start = perf_counter()
        verified = src.enrolled(d0,cap,u,n,sid,seen,names)
        h = verified.raw.methods[-1]
        seen,names = list(h.ids), list(h.names)
        require(names[:6]==rt['old_classes'] and h.fixed==rule, 'Wrong receiver or source')
        prev = load(d0,d1,n=n,split_id=sid,steering_dir=d2,continuity_dir=d3,trust_dir=d4,stack_dir=d5)
        load_s = perf_counter()-start
        start = perf_counter()
        obj = Memory(prev)
        elapsed = perf_counter()-start
        path = out/f'memory-{n}.npz'
        obj.save(path)
        obj = Memory.load(path,prev)
        require(obj.cut==({0:0,5:6,10:11,20:16}[n]), 'Incorrect previous roster')
        row = dict(sid=sid,n=n,load_s=load_s,fit_s=elapsed,state_bytes=path.stat().st_size)
        states.append((row,obj))
        print('REGISTERED',u['rx'],n,len(seen),flush=True)
    return states


def reference(dirs,n,sid,names,ids):
    with np.load(dirs[3]/f'pred-{n}.npz',allow_pickle=False) as inc, \
         np.load(dirs[5]/f'pred-{n}.npz',allow_pickle=False) as full:
        for z in (inc,full):
            require(str(z['sid'])==sid and np.array_equal(z['names'],names)
                    and np.array_equal(z['ids'],ids), 'Unmatched predictions')
        arr = {k+a:full[k+a] for k in (('','old_','new_') if n else ('','old_')) for a in BASE}
        evidence = dict(stack=full['s_stack'],stack_direct=full['s_stack_direct'],
                        continuity=inc['s_continuity'],native=inc['s_native'])
        for arm,v in evidence.items():
            require(np.array_equal(_decisions(v,names)[0],arr[arm]), 'Incorrect class table')
    return arr,tuple(evidence.values())


def forward(cfg,rt,root,u):
    import torch
    rule = flow.angle.smoke(cfg,rt)
    cap = inputs(cfg,rt,root.parent/cfg['reference'],u)
    dirs = [folder(root.parent/cfg[k],u) for k in
            ('reference','cached','prior','source_pair','prior_weight','calibration')]
    out = folder(root,u)
    out.mkdir(parents=True,exist_ok=False)
    for d in dirs:
        meta = read(d/'complete.json')
        require(meta['capsule_id']==u['capsule_id'] and not meta['truth_read'] and
                not meta['query_fit'] and meta['model']==cfg['aligned'], 'Inconsistent parent data')
    states = build(cfg,rt,cap,u,dirs,out,rule)
    start = perf_counter()
    allids = src.query_ids(cap,u,u['splits'][-1])
    lookup = {v:i for i,v in enumerate(allids)}
    features = flow.read_features(dirs[1],cap,u,allids)
    shared = perf_counter()-start
    rows = []
    for row,model in states:
        n,sid = row['n'],row['sid']
        names = model.pair.raw.methods[-1].names
        ids = src.query_ids(cap,u,sid)
        pos = np.asarray([lookup[i] for i in ids])
        start = perf_counter()
        arr,evidence = reference(dirs,n,sid,names,ids)
        chunks = []
        replayed = 0
        for j in range(0,len(pos),512):
            idx = pos[j:j+512]
            a,b = [{k:v[idx] for k,v in side.items()} for side in features]
            scores,used = model.evaluate(a,b,*[s[j:j+512] for s in evidence])
            chunks.append(scores)
            replayed += used
        row.update(replayed=replayed,count=len(ids))
        for key in chunks[0]:
            v = np.concatenate([v[key] for v in chunks])
            arr[key],arr['old_'+key] = _decisions(v,names)
            if n:
                arr['new_'+key] = _decisions(v[:,6:],names[6:])[0]+6
            if key in ('memory','mem_direct'):
                arr['s_'+key] = v
        row['decision_s'] = perf_counter()-start
        changed = np.flatnonzero(arr['memory']!=arr['stack'])
        row['switches'] = len(changed)
        # A fixed replay check on the first changed row when there is one. No label is opened.
        pick = int(changed[0]) if len(changed) else 0
        i = pos[pick]
        sample = [{k:v[i:i+1] for k,v in side.items()} for side in features]
        begin = perf_counter()
        single = model.predict_one(*sample)
        row['one_s'] = perf_counter()-begin
        require(np.allclose(single['scores'],arr['s_memory'][pick],rtol=1e-7,atol=1e-7)
                and np.allclose(single['direct'],arr['s_mem_direct'][pick],rtol=1e-7,atol=1e-7),
                'Reconstructed single-packet discrepancy')
        if u['scope']=='open':
            flow.add_verifier(cfg,root,n,ids,names,sid,arr,ALL)
        with (out/f'pred-{n}.npz').open('xb') as dest:
            np.savez(dest,ids=ids,names=names,sid=sid,**arr)
        rows.append(row)
        print('PREDICTED',u['rx'],n,len(ids),replayed,len(changed),flush=True)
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
        require(args.path=='MEMORY' and 0<=args.index<len(cfg['units']),'Wrong dispatch')
        forward(cfg,rt,root,cfg['units'][args.index])
    else:
        from .scalr_transfer_score import score
        score(cfg,rt,root)


if __name__=='__main__':
    main()
