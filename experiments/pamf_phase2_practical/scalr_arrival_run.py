"""K5 arrivals with zero old-device targets. The reserved six-device supports are excluded."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from .io import read,write,require
from .milkr.prior_fusion import head_columns
from .milkr.scalr_arrival_only import ArrivalOnly,ARMS,STAGES,original_only
from .milkr.scalr_class_holdout import HeldOut,PANEL,initial
from .milkr import scalr_response_rank as rank
from .milkr.scalr_cohort import subset
from .r42_suite_worker import _decisions
from .scalr_cold_run import increment
from .scalr_cross_pool import paired_features
from .scalr_shared_run import context
from .scalr_pooled_run import query,leaf
from . import scalr_dual as dual


MODULE='experiments.pamf_phase2_practical.scalr_arrival_run'


MODES={'arrival_only':(ArrivalOnly,ARMS,original_only),'class_holdout':(HeldOut,PANEL,initial),
       'response_rank':(rank.ResponseRank,rank.ARMS,rank.first_stage)}


def check(cfg):
    require(cfg.get('solver') in MODES,'Unknown C0 procedure')
    cls,arms,_=MODES[cfg['solver']]
    panels={2026092701:'originals',2026092702:'cross_originals'}
    require(cfg['seed'] in panels,'Unexpected reader')
    filename='pamf_phase2_scalr_'+panels[cfg['seed']]+'_20261230.json'
    reference=read(Path(__file__).parents[2]/'configs'/filename)
    fixed={k:reference[k] for k in ('parent','parent_commit','seed','source_data','aligned','recipe',
           'shots','sessions','alignment','reserve_mib','reference')}
    units=[dict(u,k=5) for u in reference['units'] if u['scope']=='closed']
    require(cfg['run_id']!=reference['run_id'] and cfg==dict(fixed,run_id=cfg['run_id'],
           solver=cfg['solver'],paths=['ARRIVAL'],units=units,expected_peak_mib=[1700],
           old_support=0,gate='disabled',primary=cls.primary,arms=list(arms))
           and fixed['aligned']==dual.E_RUN and tuple(fixed['sessions'])==STAGES and fixed['shots']==5,
           'Wrong C0 protocol, enrollment order, budget or reference')


def plan(cap,u):
    stages=[]
    for n,sid in zip(STAGES,u['splits'],strict=True):
        spec=read(cap/'splits'/(sid+'.json'))
        require(spec['protocol_schema']=='p2_min_v1' and spec['phase2_data_status']=='VALIDATED_ONCE'
                and spec['capsule_id']==u['capsule_id'] and spec['split_id']==sid
                and spec['receiver']==u['rx'] and spec['k']==5 and spec['new_count']==n
                and len(spec['registered_classes'])==n+6 and len(set(spec['support_indices']))==5*(n+6)
                and len(spec['support_indices'])==5*(n+6),'Different C0 split')
        if stages:
            old=stages[-1]
            count=len(old['registered_classes'])
            require(spec['registered_classes'][:count]==old['registered_classes'] and
                    spec['support_indices'][:count*5]==old['support_indices'],'Changed enrollment prefix')
        stages.append(spec)
    return stages


def novel_rows(cap,stage,previous_count,bank,identifiers):
    """Read only the arriving identities. Skip the first 30 records and all earlier groups."""
    selected=increment(stage,previous_count)
    offset=5*(6+previous_count)
    target=np.load(cap/'support_labels'/(stage['split_id']+'.npy'),mmap_mode='r',allow_pickle=False)
    y=target[offset:]
    require(np.array_equal(y,np.repeat(np.arange(previous_count+6,stage['new_count']+6),5))
            and len(selected)==len(y) and selected.min()>=0 and selected.max()<len(bank)
            and set(selected).isdisjoint(stage['support_indices'][:offset]),'Unexpected support or label slice')
    return bank[selected],identifiers[selected],y


def enroll(device,cap,plans,out,cls):
    state=None
    states=[]
    bank=np.load(cap/'received.npy',mmap_mode='r',allow_pickle=False)
    keys=np.load(cap/'ids.npy',mmap_mode='r',allow_pickle=False)
    for spec in plans:
        n,sid=spec['new_count'],spec['split_id']
        row=dict(n=n,sid=sid,support=5*n,old_support=0,fit_s=0.,feature_s=0.,state_bytes=0)
        if n:
            previous=0 if state is None else len(state.names)-6
            iq,ids,y=novel_rows(cap,spec,previous,bank,keys)
            tick=perf_counter()
            pair=dual.mapped(*device,iq,5)
            row['feature_s']=perf_counter()-tick
            tick=perf_counter()
            state=cls.append(state,spec['registered_classes'],ids,sid,y,*pair)
            row['fit_s']=perf_counter()-tick
            require(len(state.ids)==5*n and tuple(state.names[:6])==tuple(plans[0]['registered_classes']),
                    'Wrong number of new-only supports')
            path=out/f'arrival-{n}.npz'
            state.save(path)
            row['state_bytes']=path.stat().st_size
        states.append((state,row))
        print('REGISTERED',n,'OLD',0,'NEW',5*n,flush=True)
    return states


def predict(cfg,rt,root,u):
    import torch
    reader,bridge,_=dual._freeze(cfg,rt)
    net=dual.load_pgt2(cfg,rt,'cuda:0',aligned_run=cfg['aligned'])
    cols=head_columns(read(rt['source_contract'])['classes'],rt['old_classes'])
    device=(reader,bridge,net,cols)
    probe=np.random.default_rng(159).normal(size=(1,2,256)).astype(np.float32)
    require(all(np.isfinite(v).all() for side in dual.mapped(*device,probe,1) for v in side.values()),
            'Bad PAGR or mapped output')
    print('PGT2_SMOKE_PASS',u['rx'],flush=True)
    cap=dual.inputs(cfg,rt,root.parent/cfg['reference'],u)
    specs=plan(cap,u)
    require(specs[0]['registered_classes']==rt['old_classes'],'Wrong six-way head columns')
    out=leaf(root,u)
    out.mkdir(parents=True,exist_ok=False)
    cls,arms,head=MODES[cfg['solver']]
    states=enroll(device,cap,specs,out,cls)
    tic=perf_counter()
    final=query(cap,specs[-1])
    x=np.load(cap/'received.npy',mmap_mode='r',allow_pickle=False)[final]
    observed,rho=paired_features(*device,x,rt['batch_size'])
    features_s=perf_counter()-tic
    lookup={v:i for i,v in enumerate(final)}
    print('FEATURES',u['rx'],len(final),flush=True)
    for spec,(state,row) in zip(specs,states,strict=True):
        n,sid=row['n'],row['sid']
        names=spec['registered_classes']
        ids=query(cap,spec)
        pos=np.asarray([lookup[v] for v in ids])
        chunks=[]
        tick=perf_counter()
        for i in range(0,len(ids),256):
            a,b=(subset(pack,pos[i:i+256]) for pack in observed)
            scores=(head(a['teacher_probs'],b['teacher_probs']) if state is None
                    else state.evaluate(a,b))
            if not i and state is not None:
                t=perf_counter()
                single=state.predict_one(subset(a,slice(1)),subset(b,slice(1)))
                row['one_s']=perf_counter()-t
                require(np.allclose(single['scores'],scores[cls.primary][0],rtol=1.e-7,atol=1.e-7)
                        and np.allclose(single['direct'],scores[cls.direct_key][0],rtol=1.e-7,atol=1.e-7),
                        'Single-record and independent batch scores differ')
            part={}
            for arm in arms:
                part[arm],part['old_'+arm]=_decisions(scores[arm],names)
                if n:
                    part['new_'+arm]=_decisions(scores[arm][:,6:],names[6:])[0]+6
            chunks.append(part)
        row.update(count=len(ids),decision_s=perf_counter()-tick)
        with (out/f'pred-{n}.npz').open('xb') as f:
            np.savez_compressed(f,ids=ids,names=names,sid=sid,coherence=rho[pos],
                                **{k:np.concatenate([block[k] for block in chunks]) for k in chunks[0]})
        print('PREDICTED',u['rx'],n,len(ids),flush=True)
    write(out/'complete.json',dict(rows=[row for _,row in states],capsule_id=u['capsule_id'],
          k=5,old_support=0,model=cfg['aligned'],seed=cfg['seed'],truth_read=False,query_fit=False,
          query_s=features_s,peak_mib=torch.cuda.max_memory_reserved()/2**20))


def verify(cfg,rt,root):
    for u in cfg['units']:
        cap=dual.inputs(cfg,rt,root.parent/cfg['reference'],u)
        out=leaf(root,u)
        meta=read(out/'complete.json')
        require(meta['old_support']==0 and not meta['truth_read'] and not meta['query_fit']
                and meta['capsule_id']==u['capsule_id'] and meta['seed']==cfg['seed']
                and meta['model']==cfg['aligned'],'Different C0 outputs')
        for spec,row in zip(plan(cap,u),meta['rows'],strict=True):
            n=spec['new_count']
            ids=query(cap,spec)
            require(row['n']==n and row['old_support']==0 and row['support']==5*n
                    and row['count']==len(ids),'Cold-start sample count mismatch')
            with np.load(out/f'pred-{n}.npz',allow_pickle=False) as f:
                require(np.array_equal(f['ids'],ids) and list(f['names'])==spec['registered_classes']
                        and str(f['sid'])==spec['split_id']==row['sid'],'Different C0 output roster')
                for arm in cfg['arms']:
                    for pre,lo,hi in [('',0,n+6),('old_',0,6)]+([('new_',6,n+6)] if n else []):
                        v=f[pre+arm]
                        require(v.shape==ids.shape and ((v>=lo)&(v<hi)).all(),'Invalid prediction')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('op',choices=['launch','predict','score'])
    parser.add_argument('--config',required=True)
    parser.add_argument('--path')
    parser.add_argument('--index',type=int)
    args=parser.parse_args()
    cfg,rt,root=context(args.config)
    check(cfg)
    if args.op=='launch':
        from .scalr_shared_dispatch import launch
        launch(args.config,module=MODULE,verify_rows=verify,live_queue=cfg['solver']!='response_rank')
    elif args.op=='predict':
        require(args.path=='ARRIVAL' and 0<=args.index<len(cfg['units']),'Unexpected C0 job')
        predict(cfg,rt,root,cfg['units'][args.index])
    else:
        from .scalr_pooled_score import score
        score(cfg,rt,root)


if __name__=='__main__':
    main()
