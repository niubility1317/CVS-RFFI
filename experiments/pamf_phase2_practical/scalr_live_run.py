"""B1 joint deployment test. Read current IQ, never other runs' decision tables at inference."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from .io import read,write,require
from . import scalr_dual as dual
from .scalr_shared_run import context
from .scalr_single_packet import Frontend,Snapshot,POLICIES,OSR_RELEASE
from .scalr_paired_handoff import candidates,prepare


MODULE='experiments.pamf_phase2_practical.scalr_live_run'


def check(cfg):
    if cfg['solver']=='phase_handoff':
        cached=read(Path(__file__).parents[2]/'configs/pamf_phase2_scalr_cached_handoff_20261230.json')
        require(cached['solver']=='cached_handoff' and cfg['run_id']!=cached['run_id'] and
                cfg==dict(cached,run_id=cfg['run_id'],solver='phase_handoff',backcheck=cached['run_id']),
                'Different phase-batch input or policy')
        return check(cached)
    if cfg['solver']=='cached_handoff':
        live=read(Path(__file__).parents[2]/'configs/pamf_phase2_scalr_live_handoff_20261230.json')
        require(live['solver']=='live_handoff' and cfg['run_id']!=live['run_id']
                and cfg==dict(live,run_id=cfg['run_id'],solver='cached_handoff',backcheck=live['run_id']),
                'Cached readout requires the same live experiment')
        return check(live)
    from .scalr_handoff_panel import check as check_source
    prior=read(Path(__file__).parents[2]/'configs/pamf_phase2_scalr_confirmed_handoff_20261230.json')
    check_source(prior)
    fixed=('parent','parent_commit','seed','source_data','aligned','open_source','recipe','shots','sessions',
           'alignment','units','reference','cached','prior','source_pair','prior_weight','calibration',
           'memory_source','source','primary')
    require(all(cfg[k]==prior[k] for k in fixed) and cfg['solver']=='live_handoff' and cfg['paths']==['LIVE']
            and cfg['backcheck']==prior['run_id'] and cfg['arms']==list(POLICIES)
            and cfg['verifiers']=={k:prior['verifiers'][k] for k in ('R182','R220')}
            and cfg['verifiers']['R220']['run_id']==OSR_RELEASE,'Wrong live enrollment or comparison')


def compare_outputs(reference,actual):
    require(set(reference)==set(actual),'Bad evidence keys')
    error=0.
    for key,old in reference.items():
        x=actual[key]
        if isinstance(old,(float,int,np.number,np.ndarray)):
            require(np.shape(old)==np.shape(x) and np.allclose(old,x,atol=1.e-7,rtol=1.e-7),
                    'Different prepared output '+key)
            error=max(error,float(np.max(np.abs(np.asarray(old,float)-np.asarray(x,float)))))
        else:
            require(old==x,'Mismatch for '+key)
    return error


def predict(cfg,rt,root):
    import torch
    from experiments.osr import aligned_pagr as gate
    from experiments.osr.shared_readout_verifier import RULES
    home=root.parent
    u=cfg['units'][0]
    cap=dual.inputs(cfg,rt,home/cfg['reference'],u)
    release=home.parent/'releases'/(OSR_RELEASE+'-release')
    plan=read(release/'configs/osr_aligned_220.json')
    require(plan['capsule']==u['capsule_id'] and plan['recovery_run']==cfg['aligned']
            and plan['aligned_run']==cfg['reference'] and plan['seed']==cfg['seed'] and
            plan['classifier']=='R88' and plan['recipe']==cfg['recipe'],'Mismatched verifier inputs')
    packed=cfg['solver']=='phase_handoff'
    if packed:
        from .scalr_packed_pair import PhaseFrontend
        front=PhaseFrontend.load(cfg,rt)
    else:
        front=Frontend.load(cfg,rt)
    probe=np.random.default_rng(712).normal(size=(2,256)).astype('float32')
    if packed:
        payload,diff=front.timed(probe,reference=True)
        require(max(diff['mapped'],diff['verifier'])<.001,'Different feature space after packing')
        print('PACKED_PROBE_PASS',diff['mapped'],diff['verifier'],flush=True)
    else:
        payload=front.extract(probe)
    tolerance=.0005 if packed else 1.e-6
    baseline=dual.mapped(front.reader,front.bridge,front.net,front.columns,probe[None],1)
    for orig,new in zip(baseline,payload[0],strict=True):
        require(set(orig)==set(new) and all(np.allclose(orig[k],new[k],atol=tolerance,rtol=tolerance) for k in orig),
                'PAMF features changed in shared extraction')
    print('SHARED_PAMF_SMOKE_PASS',flush=True)
    states={}
    times={}
    cached=cfg['solver']=='cached_handoff'
    front_times=[]
    references={}
    logits={n:[] for n in cfg['sessions']}
    for n in cfg['sessions']:
        start=perf_counter()
        snapshot=Snapshot.load(front,cfg,home,n,cached=cached or packed)
        elapsed=perf_counter()-start
        result,item,table,_,_=snapshot.evaluate(payload)
        error=compare_outputs(candidates(snapshot.classifier.registration,*payload[0]),item)
        # Validate the live per-name API and its equivalent all-name form.
        for i in (0,n+5):
            name=snapshot.verifier.names[i]
            ref=snapshot.verifier.verify(probe,name,space=gate.INPUT,method='paired')
            require(abs(ref['margin']-table[i,RULES.index('locked_history_paired')])<1.e-7,
                    'Standalone verification mismatch')
        live=snapshot.predict_one(probe)
        idx,s=result['R220']['hold_consensus']
        require(live['candidate']==snapshot.verifier.names[idx] and abs(live['margin']-s)<1.e-7
                and live['accepted']==(s>=0),'Inconsistent public endpoint')
        if cached:
            references[n]=prepare(snapshot.classifier.registration)
        states[n]=snapshot
        times[n]=dict(load_s=elapsed,probe_error=error,frontend=[],classify=[],verify=[],legacy=[],paired_fast=[],
                      max_error=error,fields=len(item),early=0,history=0,reviewed=0)
        if cached:
            times[n]['cache_bytes']=snapshot.classifier.projections.nbytes
            times[n]['reference']='R123'
        print('REAL_STATE_PASS',n+6,error,flush=True)
    before=[[v.clone() for v in m.state_dict().values()] for m in (front.reader,front.net)]
    with np.load(cap/'query.npz',allow_pickle=False) as z:
        require(set(z)=={'ids','iq'},'Unexpected query data')
        ids,records=z['ids'],z['iq']
    require(len(set(ids))==len(ids)==1728 and records.shape==(len(ids),2,256)
            and set(ids).isdisjoint(states[20].verifier.ids),'Invalid query set')
    out=root/'replay'
    out.mkdir()
    rows={(g,n):[] for n in states for g in cfg['verifiers']}
    for i,iq in enumerate(records):
        if packed:
            payload,profile=front.timed(iq,reference=True,serial_first=i%2==0)
            extraction=profile['recovery']+profile['packed']
            front_times.append(profile)
        else:
            tick=perf_counter()
            payload=front.extract(iq)
            extraction=perf_counter()-tick
        for n,state in states.items():
            # Alternate execution order. Reference and cached classifier use the same packet and features.
            if cached and i%2==0:
                start=perf_counter()
                ref=candidates(references[n],*payload[0])
                ref_s=perf_counter()-start
            values,item,_,a,b=state.evaluate(payload)
            t=times[n]
            t['frontend'].append(extraction)
            t['classify'].append(a)
            t['verify'].append(b)
            # No query result changes the model, gate, policy, or time sample.
            t['early']+=int(item['initial_vote']>=0)
            t['history']+=int(item['prior_vote']>=0)
            t['reviewed']+=int(item['replayed'])
            if cached or packed:
                logits[n].append([item[k] for k in ('raw','direct','scores')])
            if cached or i%32==0 or i==len(records)-1:
                if not cached or i%2:
                    start=perf_counter()
                    ref=candidates(references[n] if cached else state.classifier.registration,*payload[0])
                    ref_s=perf_counter()-start
                t['legacy'].append(ref_s)
                t['paired_fast'].append(a)
                t['max_error']=max(t['max_error'],compare_outputs(ref,item))
            for g,arms in values.items():
                rows[g,n].append([arms[key] for key in POLICIES])
        if (i+1)%32==0:
            print('LIVE_PACKETS',i+1,'of',len(ids),flush=True)
    for model,prior in zip((front.reader,front.net),before,strict=True):
        require(all(torch.equal(a,b) for a,b in zip(model.state_dict().values(),prior,strict=True)),
                'Frozen front end changed')
    for (tag,n),trace in rows.items():
        data=np.asarray(trace)
        state=states[n]
        extra={'class_scores':np.asarray(logits[n]).transpose(1,0,2)} if (cached or packed) and tag=='R220' else {}
        with (out/f'{tag}-{n+6}.npz').open('xb') as f:
            np.savez_compressed(f,ids=ids,sid=state.sid,names=state.verifier.names,policies=POLICIES,
                                winners=data[:,:,0].T.astype(np.int64),scores=data[:,:,1].T,**extra)
    def quantiles(seconds):
        return dict(zip(('p50_ms','p95_ms','mean_ms'),
                   [float(x)*1000 for x in (*np.percentile(seconds,[50,95]),np.mean(seconds))],strict=True))
    for t in times.values():
        t['total']=np.sum([t[k] for k in ('frontend','classify','verify')],axis=0)
        t['paired_count']=len(t['legacy'])
        if packed:
            require(len(front_times)==len(ids),'Missing paired front-end measurements')
            serial=np.asarray([profile['serial'] for profile in front_times])
            combined=np.asarray([profile['packed'] for profile in front_times])
            recovery=np.asarray([profile['recovery'] for profile in front_times])
            t['phase_batch']=dict(count=len(serial),recovery=quantiles(recovery),
                    serial=quantiles(serial),packed=quantiles(combined),serial_front=quantiles(serial+recovery),
                    serial_total=quantiles(serial+recovery+t['classify']+t['verify']),
                    faster_packets=int((combined<serial).sum()),
                    max_scatter=max(p['mapped'] for p in front_times),
                    max_verifier=max(p['verifier'] for p in front_times))
        if cached:
            require(t['paired_count']==len(ids),'Every packet must be compared')
            t['reference_total']=quantiles(np.sum([t[k] for k in ('frontend','legacy','verify')],axis=0))
            t['faster_packets']=int((np.asarray(t['legacy'])>np.asarray(t['paired_fast'])).sum())
        for k in ('frontend','classify','verify','total','legacy','paired_fast'):
            t[k]=quantiles(t[k])
    write(out/'timing.json',{str(n+6):v for n,v in times.items()})
    write(out/'complete.json',dict(status='BLIND',truth_read=False,query_fit=False,capsule_id=u['capsule_id'],
            packets=len(ids),b1=True,model=cfg['aligned'],peak_mib=torch.cuda.max_memory_reserved()/2**20))


def verify(cfg,rt,root):
    u=cfg['units'][0]
    info=read(root/'replay/complete.json')
    require(info['capsule_id']==u['capsule_id'] and info['packets']==1728 and info['b1']
            and not info['truth_read'] and not info['query_fit'] and info['model']==cfg['aligned'],
            'Mismatched handoff state')
    cap=dual.inputs(cfg,rt,root.parent/cfg['reference'],u)
    with np.load(cap/'query.npz',allow_pickle=False) as z:
        ids=z['ids']
    for gate in cfg['verifiers']:
        for n,sid in zip(cfg['sessions'],u['splits'],strict=True):
            with np.load(root/f'replay/{gate}-{n+6}.npz',allow_pickle=False) as f:
                p,s=f['winners'],f['scores']
                require(str(f['sid'])==sid and np.array_equal(f['ids'],ids) and len(f['names'])==n+6
                        and list(f['policies'])==cfg['arms'] and p.shape==s.shape==(len(POLICIES),len(ids))
                        and ((p>=0)&(p<n+6)).all() and np.isfinite(s).all(),'Invalid joint result')
                require(np.array_equal(s[0],s[-1]),'Changed original membership score')
                if cfg['solver'] in ('cached_handoff','phase_handoff') and gate=='R220':
                    z=f['class_scores']
                    require(z.shape==(3,len(ids),n+6) and np.isfinite(z).all(),'Missing classification geometry')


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
        launch(args.config,module=MODULE,verify_rows=verify,live_queue=True)
    elif args.op=='predict':
        require(args.index==0 and args.path=='LIVE','Unknown live row')
        predict(cfg,rt,root)
    else:
        from .scalr_handoff_score import score,compare_offline
        score(cfg,root)
        compare_offline(cfg,root)


if __name__=='__main__':
    main()
