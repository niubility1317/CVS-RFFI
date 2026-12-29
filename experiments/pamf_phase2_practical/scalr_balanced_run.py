"""K5 matched same-packet R117 evaluation with cyclic exposure to different registration ages."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from . import scalr_corroborate_run as previous,scalr_transfer_run as pilot
from . import scalr_continuity_run as flow
from .io import read,write,require
from .milkr.scalr_balanced_order import Balanced,ADDED,ARMS,schedules,subset
from .r42_suite_worker import _decisions
from .scalr_dual import folder,inputs
from .scalr_native_run import sources
from .scalr_shared_run import context


MODULE='experiments.pamf_phase2_practical.scalr_balanced_run'


def check(cfg):
    prior=read(Path(__file__).parents[2]/'configs/pamf_phase2_scalr_originals_20261230.json')
    previous.check(prior)
    require(cfg['run_id']!=prior['run_id'] and
            cfg==dict(prior,run_id=cfg['run_id'],solver='balanced_order',paths=['CYCLE'],
                      source=prior['run_id'],arms=list(ARMS),primary='order_mean',expected_peak_mib=[1800]),
            'Wrong enrolled data, upstream score or verifier')


def register(cfg,rt,u,cap,source,rule,out):
    states=[]
    names,seen=[],[]
    for n,sid in zip(cfg['sessions'],u['splits'],strict=True):
        t=perf_counter()
        pair=pilot.enrolled(source,cap,u,n,sid,seen,names)
        h=pair.raw.methods[-1]
        seen,names=list(h.ids),list(h.names)
        require(names[:6]==rt['old_classes'] and h.fixed==rule,'Different receiver or source rule')
        if n==0:
            initial=pair
        load=perf_counter()-t
        t=perf_counter()
        state=Balanced.fit(pair,initial,sid)
        elapsed=perf_counter()-t
        path=out/f'cycle-{n}.npz'
        state.save(path)
        row=dict(n=n,sid=sid,load_s=load,fit_s=elapsed,state_bytes=path.stat().st_size,
                 registered=len(seen),orders=1+len(state.models))
        states.append((state,row))
        print('REGISTERED',u['rx'],n,len(seen),row['orders'],flush=True)
    return states


def evaluate(state,row,arr,pred,views,positions):
    names=state.names
    n=len(names)-6
    start=perf_counter()
    chunks=[]
    spread=[]
    raw,direct=pred[:2]
    for i in range(0,len(positions),256):
        ix=positions[i:i+256]
        a,b=(subset(view,ix) for view in views)
        values,dispersion=state.evaluate(a,b,raw[i:i+256],direct[i:i+256])
        if not i:
            reference=dict(classes=names,coordinate_version='aligned/S0Q0/'+state.split+'/originals117',
                           scores=raw[0],direct=direct[0])
            t=perf_counter()
            single=state.predict_one(subset(a,slice(0,1)),subset(b,slice(0,1)),reference)
            row['one_s']=perf_counter()-t
            for key,field in [('scores','order_mean'),('direct','order_direct')]:
                require(np.allclose(single[key],values[field][0],atol=1.e-7,rtol=1.e-7),
                        'Single-packet scores changed')
        chunks.append(values)
        spread.append(dispersion)
    for arm in ADDED:
        z=np.concatenate([v[arm] for v in chunks])
        require(np.isfinite(z).all(),'Nonfinite order score')
        arr[arm],arr['old_'+arm]=_decisions(z,names)
        if n:
            arr['new_'+arm]=_decisions(z[:,6:],names[6:])[0]+6
        if arm in ('order_mean','order_direct'):
            arr['s_'+arm]=z
    require(np.array_equal(arr['order_within']<6,arr['originals']<6),'Unexpected cross-group movement')
    if n<=5:
        for arm in ADDED:
            require(np.array_equal(arr[arm],arr['orig_direct' if arm=='order_direct' else 'originals']),
                    'The single order must reproduce R117')
    v=arr['s_order_mean']
    winners=arr['order_mean']
    votes=np.stack([arr[k] for k in ('originals','rotate_1','rotate_2','rotate_3')[:len(schedules(n))]])
    arr['vote_share']=(votes==winners).mean(0)
    arr['winner_std']=np.concatenate(spread)[np.arange(len(v)),winners]
    arr['gap']=np.diff(np.sort(v,axis=1)[:,-2:],axis=1).ravel()/v.std(1).clip(min=1.e-8)
    row.update(count=len(v),changed=int((winners!=arr['originals']).sum()),
               disagreement=int((votes!=votes[0]).any(0).sum()),decision_s=perf_counter()-start)


def forward(cfg,rt,root,u):
    import torch
    rule=flow.angle.smoke(cfg,rt)
    cap=inputs(cfg,rt,root.parent/cfg['reference'],u)
    original,base,early=[folder(root.parent/cfg[k],u) for k in ('reference','source','cached')]
    for d in (original,base,early):
        meta=read(d/'complete.json')
        require(meta['capsule_id']==u['capsule_id'] and not meta['truth_read'] and
                not meta['query_fit'] and meta['model']==cfg['aligned'],'Different fixed evidence')
    out=folder(root,u)
    out.mkdir(parents=True,exist_ok=False)
    states=register(cfg,rt,u,cap,original,rule,out)
    start=perf_counter()
    allids=pilot.query_ids(cap,u,u['splits'][-1])
    index={key:i for i,key in enumerate(allids)}
    features=flow.read_features(early,cap,u,allids)
    elapsed=perf_counter()-start
    print('FEATURES',u['rx'],len(allids),flush=True)
    rows=[]
    for state,row in states:
        n,sid=row['n'],row['sid']
        ids=pilot.query_ids(cap,u,sid)
        positions=np.asarray([index[v] for v in ids])
        arr,pred=sources((base,early),n,sid,state.names,ids)
        evaluate(state,row,arr,pred,features,positions)
        if u['scope']=='open':
            flow.add_verifier(cfg,root,n,ids,state.names,sid,arr,cfg['arms'])
        with (out/f'pred-{n}.npz').open('xb') as f:
            np.savez_compressed(f,ids=ids,names=state.names,sid=sid,**arr)
        rows.append(row)
        print('PREDICTED',u['rx'],n,len(ids),row['disagreement'],flush=True)
    write(out/'complete.json',dict(rows=rows,query_s=elapsed,capsule_id=u['capsule_id'],
          model=cfg['aligned'],query_fit=False,truth_read=False,peak_mib=torch.cuda.max_memory_reserved()/2**20))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('op',choices=['launch','predict','score'])
    p.add_argument('--config',required=True)
    p.add_argument('--index',type=int)
    p.add_argument('--path')
    args=p.parse_args()
    cfg,rt,root=context(args.config)
    check(cfg)
    if args.op=='launch':
        from .scalr_shared_dispatch import launch
        launch(args.config,module=MODULE,verify_rows=pilot.verify,native_queue=True)
    elif args.op=='predict':
        require(args.path=='CYCLE' and 0<=args.index<len(cfg['units']),'Unexpected receiver')
        forward(cfg,rt,root,cfg['units'][args.index])
    else:
        from .scalr_balance_score import score
        score(cfg,rt,root)


if __name__=='__main__':
    main()
