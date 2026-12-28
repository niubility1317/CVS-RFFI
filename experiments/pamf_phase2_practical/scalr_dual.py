"""WiSig dual-PAMF paired experiment. Only registered supports enter the estimator."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter
import numpy as np

from .io import read,write,require
from .episodic_io import load_task
from .episodic_experiment import split_rows
from .milkr.prior_fusion import head_columns
from .milkr.scalr_pagr_fusion import Dual,ARMS,GATES
from .scalr_pagr_legacy import load_pgt2,restore,PGT_RUN,LEGACY
from .scalr_shared_run import context,mapping
from .scalr_registration import Registration
from .scalr_pilot import _freeze
from .r42_suite_worker import _decisions

MODULE='experiments.pamf_phase2_practical.scalr_dual'
E_RUN='20261228-phase1-wisig-crop24-cde-m3-r01'
OSR='20261226-phase2-osr-continual-wisig-s2026092701-r02'


def check(c):
    require(c['legacy']==PGT_RUN and c['aligned']==E_RUN and c['source_data']==LEGACY and
            c['open_source']==OSR and c['seed']==2026092701 and c['sessions']==[0,5,10,20] and
            c['shots']==5 and c['paths']==['DUAL'] and c['alignment']==dict(version='wisig-24-same-prefix-v2',
            common_delay=24,upstream_removed=0,window=[24,280],fs_hz=25000000),'Invalid dual experiment')
    expected=[(m,r,'open' if r=='1-20' else 'closed') for m in ('legacy','aligned') for r in ('1-1','14-7','1-20')]
    require([(u['mode'],u['rx'],u['scope']) for u in c['units']]==expected,'Wrong receiver scope')
    for a,b in zip(c['units'][:3],c['units'][3:],strict=True):
        require(a['splits']==a['parent_splits']==b['parent_splits'] and
                len(set(a['splits']+b['splits']))==8 and a['capsule_id']!=b['capsule_id'],'Unpaired split')


def folder(root,u):
    return root/u['scope']/u['mode']/u['rx']


def inputs(cfg,rt,root,u):
    new=u['mode']=='aligned'
    if u['scope']=='closed':
        cap=(root if new else Path(rt['data_root']))/'capsules'/u['pool']/u['episode']/u['rx']
    else:
        cap=root/'open_capsule' if new else root.parent/cfg['open_source']/'capsule'
    m=read(cap/'manifest.json')
    require(m['capsule_id']==u['capsule_id'] and m['receiver']==u['rx'] and
            m['phase2_data_status']=='VALIDATED_ONCE' and m['protocol_schema']=='p2_min_v1'
            and m.get('alignment')==(cfg['alignment'] if new else None),'Mismatched window')
    if u['scope']=='open':
        require(m['split_ids']==u['splits'] and m['k']==5 and not m['query_fit_access'] and
                not m['clean_source_runtime_access'] and m['single_leo_observation'],'Wrong OSR protocol')
    return cap


def mapped(reader,bridge,net,columns,x,batch):
    raw=mapping(reader,bridge,None,columns,x,batch,include_wave=True)
    rec=mapping(reader,bridge,None,columns,restore(net,x,batch),batch,include_wave=False)
    rec['observed_iq']=x
    return raw,rec


def register(cfg,rt,root,u,reader,bridge,net,rule):
    cap=inputs(cfg,rt,root,u)
    out=folder(root,u)
    out.mkdir(parents=True,exist_ok=False)
    known=[]
    seen=[]
    rows=[]
    states=[]
    opened=u['scope']=='open'
    columns=head_columns(read(rt['source_contract'])['classes'],rt['old_classes'])
    for n,sid in zip(cfg['sessions'],u['splits'],strict=True):
        start=len(known)
        if opened:
            with np.load(cap/(sid+'.npz'),allow_pickle=False) as a:
                require(set(a)=={'ids','iq','y','names','split_id','capsule_id'} and a['split_id'].item()==sid
                        and a['capsule_id'].item()==u['capsule_id'],'Unexpected support data')
                ids,x,y,names=a['ids'].tolist(),a['iq'],a['y'],a['names'].tolist()
        else:
            t=load_task(cap,sid,stage='C' if n else 'B')
            s=t['split']
            require(s['k']==5 and s['new_count']==n and s['registered_classes'][:start]==known
                    and t['support_ids'][:len(seen)].tolist()==seen,'Prior supports changed')
            names=s['registered_classes'][start:]
            ids,x,y=t['support_ids'][len(seen):].tolist(),t['support_x'][len(seen):],t['support_y'][len(seen):]
        known.extend(names)
        seen.extend(ids)
        require(len(known)==len(set(known))==n+6 and known[:6]==rt['old_classes']
                and len(seen)==len(set(seen))==len(known)*5 and x.shape==(len(ids),2,256)
                and np.array_equal(y,np.repeat(np.arange(start,n+6),5)),'Wrong physical support')
        tic=perf_counter()
        a,b=mapped(reader,bridge,net,columns,x,5)
        feature_s=perf_counter()-tic
        tic=perf_counter()
        def update(previous,path,data):
            version=u['mode']+'/'+path+'/'+sid
            if previous is None:
                return Registration.start(names,data,y,ids,path=path,version=version,fixed=rule,readout='neighbor')
            return previous.append(names,data,y,ids,version=version)
        raw=update(states[-1].raw if states else None,'S0Q0',a)
        rec=update(states[-1].restored if states else None,'PGT2_F',b)
        state=Dual.fit(raw,rec,opened)
        elapsed=perf_counter()-tic
        state.save(out,n)
        states.append(state)
        rows.append(dict(n=n,sid=sid,feature_s=feature_s,fit_s=elapsed,registered=len(seen)))
        print('REGISTERED',u['mode'],u['rx'],n,len(seen),flush=True)
    if opened:
        with np.load(cap/'query.npz',allow_pickle=False) as d:
            require(set(d)=={'iq','ids'},'Unexpected query fields')
            qid,iq=d['ids'],d['iq']
            require(len(qid)==len(set(qid))==1728 and iq.shape==(1728,2,256) and
                    not set(qid).intersection(seen),'Wrong open query IDs')
    else:
        qid,iq=split_rows(cap,s),t['query_x']
        index=np.full(t['manifest']['received_count'],-1,dtype=int)
        index[qid]=np.arange(len(qid))
    tic=perf_counter()
    features=mapped(reader,bridge,net,columns,iq,rt['batch_size'])
    query_s=perf_counter()-tic
    print('FEATURES',u['rx'],len(qid),flush=True)
    for state,row in zip(states,rows,strict=True):
        n,sid=row['n'],row['sid']
        query=qid if opened else split_rows(cap,read(cap/'splits'/(sid+'.json')))
        pos=np.arange(len(qid)) if opened else index[query]
        require((pos>=0).all(),'Missing query rows')
        predictions=[]
        tic=perf_counter()
        for i in range(0,len(pos),rt['decision_batch']):
            batch=[{k:v[pos[i:i+rt['decision_batch']]] for k,v in m.items()} for m in features]
            values,gates=state.predict(*batch)
            if i==0:
                probe=[{k:v[:1] for k,v in m.items()} for m in batch]
                ref=Dual.load(out,n) if n==20 else state
                ref_v,ref_g=ref.predict(*probe)
                for refset,full in [(ref_v,values),(ref_g,gates)]:
                    require(all(np.allclose(refset[k],v[:1],atol=1e-7,rtol=1e-9)
                                for k,v in full.items()),'Single-record/reloaded decision differs')
            block={}
            for key in ARMS:
                block[key],block['old_'+key]=_decisions(values[key],known[:6+n])
            for g,v in gates.items():
                require(np.isfinite(v).all(),'Invalid verifier')
                block['gate_'+g]=v[np.arange(len(v)),block['dual']]
            predictions.append(block)
        row['decision_s']=perf_counter()-tic
        with (out/f'pred-{n}.npz').open('xb') as fh:
            np.savez_compressed(fh,ids=query,names=known[:6+n],sid=sid,
                                **{k:np.concatenate([b[k] for b in predictions]) for k in predictions[0]})
        print('PREDICTED',u['mode'],u['rx'],n,len(query),flush=True)
    write(out/'complete.json',dict(rows=rows,query_s=query_s,capsule_id=u['capsule_id'],truth_read=False,
                                   query_fit=False,physical='received',model=cfg[u['mode']]))


def verify(cfg,rt,root):
    for u in cfg['units']:
        cap=inputs(cfg,rt,root,u)
        out=folder(root,u)
        d=read(out/'complete.json')
        require(not d['truth_read'] and not d['query_fit'] and d['capsule_id']==u['capsule_id']
                and d['model']==cfg[u['mode']],'Invalid completion')
        for n,sid,row in zip(cfg['sessions'],u['splits'],d['rows'],strict=True):
            if u['scope']=='open':
                with np.load(cap/'query.npz',allow_pickle=False) as t:
                    q=t['ids']
            else:
                q=split_rows(cap,read(cap/'splits'/(sid+'.json')))
            with np.load(out/f'pred-{n}.npz',allow_pickle=False) as z:
                keys=[*ARMS,*['old_'+k for k in ARMS]]
                if u['scope']=='open':
                    keys+=['gate_'+g for g in GATES]
                require(z['sid'].item()==row['sid']==sid and np.array_equal(z['ids'],q)
                        and all(z[k].shape==q.shape for k in keys),'Unpaired predictions')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('op',choices=['launch','predict','build','score'])
    parser.add_argument('--config',required=True)
    parser.add_argument('--index',type=int)
    parser.add_argument('--path')
    args=parser.parse_args()
    cfg,rt,root=context(args.config)
    check(cfg)
    require(Path(rt['data_root']).name==LEGACY,'Wrong original bank')
    if args.op=='launch':
        from .scalr_shared_dispatch import launch
        launch(args.config,module=MODULE,verify_rows=verify)
    elif args.op=='score':
        from .scalr_dual_score import score
        score(cfg,rt,root)
    elif args.op=='build':
        from .scalr_dual_build import build
        build(cfg,rt,root,cfg['units'][args.index])
    else:
        import torch
        require(args.path=='DUAL' and 0<=args.index<6,'Invalid worker')
        u=cfg['units'][args.index]
        reader,bridge,rule=_freeze(cfg,rt)
        net=load_pgt2(cfg,rt,'cuda:0',aligned_run=E_RUN if u['mode']=='aligned' else None)
        probe=np.random.default_rng(0).normal(size=(2,2,256)).astype('float32')
        restored=restore(net,probe,2)
        require(np.allclose(restored[:1],restore(net,probe[:1],1),atol=.001,rtol=.001),'Cross-packet coupling')
        print('PGT2_SMOKE_PASS',u['mode'],args.index,flush=True)
        before=[[a.clone() for a in m.state_dict().values()] for m in (reader,net)]
        if u['mode']=='aligned':
            subprocess.run([sys.executable,'-u','-m',MODULE,'build','--config',args.config,'--index',str(args.index)],
                           env=dict(os.environ,CUDA_VISIBLE_DEVICES=''),check=True)
        register(cfg,rt,root,u,reader,bridge,net,rule)
        for model,frozen in zip((reader,net),before,strict=True):
            require(all(torch.equal(a,b) for a,b in zip(model.state_dict().values(),frozen,strict=True)),'Model changed')


if __name__=='__main__':
    main()
