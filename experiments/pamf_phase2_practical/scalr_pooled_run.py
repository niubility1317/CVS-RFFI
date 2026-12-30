"""Evaluate a chronological budget sweep on existing, delay-corrected WiSig observations."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from .data import identity
from .io import read, write, require
from .episodic_experiment import split_rows
from .milkr.prior_fusion import head_columns
from .milkr.scalr_shared_budget import ARMS, SESSIONS, SharedBudget, subset
from .milkr import scalr_protected_budget as protected
from .r42_suite_worker import _decisions
from .scalr_cross_pool import paired_features
from .milkr.scalr_view_contrast import EXTRA,OneShot
from .milkr.scalr_head_response import RESPONSE,HeadResponse
from .milkr.scalr_phase_precision import PRECISION,PhasePrecision
from .scalr_shared_run import context
from .scalr_transfer_run import fit_r42
from . import scalr_dual as dual


MODULE = 'experiments.pamf_phase2_practical.scalr_pooled_run'
PANELS = {
    2026092701: ('pamf_phase2_scalr_neighbor_grid_20261227.json',
                 '20261228-phase2-scalr-r88-pagr-dual-wisig-s2026092701-r97'),
    2026092702: ('pamf_phase2_scalr_fresh_neighbor_grid_measured_20261227.json',
                 '20261230-phase2-scalr-cross-pool-wisig-s2026092702-r105'),
}


SINGLE={
    'view_contrast':(OneShot,EXTRA,'view_metric','view_direct'),
    'head_response':(HeadResponse,RESPONSE,'response','response_direct'),
    'phase_precision':(PhasePrecision,PRECISION,'precision','precision_direct'),
}


def check(cfg):
    if cfg.get('solver')=='protected_budget':
        file=('pamf_phase2_scalr_pooled_budget_20261230.json' if cfg.get('seed')==2026092701
              else 'pamf_phase2_scalr_cross_budget_20261230.json')
        parent=read(Path(__file__).parents[2]/'configs'/file)
        check(parent)
        budgets=cfg.get('budgets')
        require(budgets in ([10],[20],[10,20]),'Expected K10 or K20')
        units=[u for u in parent['units'] if u['k'] in budgets]
        require(cfg['run_id']!=parent['run_id'] and cfg==dict(parent,run_id=cfg['run_id'],
                units=units,solver='protected_budget',arms=list(protected.ARMS),
                primary='rank_paired',budgets=budgets,budget_parent=parent['run_id']),
                'Changed registered records or budget for protected ranking')
        return
    if cfg.get('solver') in SINGLE:
        _,extra,key,_=SINGLE[cfg['solver']]
        parent=read(Path(__file__).parents[2]/'configs'/(
            'pamf_phase2_scalr_pooled_budget_20261230.json' if cfg['seed']==2026092701
            else 'pamf_phase2_scalr_cross_budget_20261230.json'))
        require(parent['solver']=='shared_budget','Need frozen K1 source')
        check(parent)
        units=[u for u in parent['units'] if u['k']==1]
        require(cfg['run_id']!=parent['run_id'] and cfg==dict(parent,run_id=cfg['run_id'],
                units=units,solver=cfg['solver'],arms=list((*ARMS,*extra)),
                primary=key,budget_parent=parent['run_id']),'Changed one-shot scope')
        return
    require(cfg['seed'] in PANELS, 'Wrong frozen reader')
    prior, source = PANELS[cfg['seed']]
    plan = read(Path(__file__).parents[2]/'configs'/prior)
    require(cfg['solver']=='shared_budget' and cfg['paths']==['BUDGET'] and cfg['gate']=='disabled'
            and cfg['reference']==source and cfg['aligned']==dual.E_RUN and cfg['source_data']==dual.LEGACY
            and cfg['arms']==list(ARMS) and cfg['primary']=='pooled' and tuple(cfg['sessions'])==SESSIONS
            and cfg['alignment']==dict(version='wisig-24-same-prefix-v2',common_delay=24,
                upstream_removed=0,window=[24,280],fs_hz=25000000)
            and all(cfg[x]==plan[x] for x in ('seed','parent','parent_commit','sessions'))
            and len(cfg['units'])==len(plan['units']), 'Wrong paired budget contract')
    for u, ref in zip(cfg['units'],plan['units'],strict=True):
        require(all(u[k]==ref[k] for k in ('pool','episode','rx','k')) and
                u['mode']=='aligned' and u['scope']=='closed' and u['parent_splits']==ref['splits']
                and len(set(u['splits']))==len(u['splits'])==len(SESSIONS) and
                u['capsule_id']==':'.join((source,u['pool'],u['episode'],u['rx'])),
                'Unexpected support budget or receiver')


def leaf(root,u):
    return root/u['pool']/u['rx']/f"K{u['k']}"


def methods(k,cfg=None):
    if cfg and cfg.get('solver')=='protected_budget':
        require(k in cfg['budgets'],'Unknown stage budget')
        return (*protected.ARMS,'R42')
    if cfg and cfg.get('solver') in SINGLE:
        require(k==1,'One-shot contrast requires one observation')
        return (*ARMS,*SINGLE[cfg['solver']][1],'R42')
    return (*ARMS,'R42','R13') if k==5 else (*ARMS,'R42')


def task(cfg,rt,root,u):
    """R97/R105 preserved the parent row order. Reuse the R10 index, never its old IQ."""
    parent = Path(rt['data_root'])
    cap = dual.inputs(cfg,rt,root.parent/cfg['reference'],u)
    old = parent/'capsules'/u['pool']/u['episode']/u['rx']
    meta = read(old/'manifest.json')
    require(parent.name==cfg['source_data'] and meta['capsule_id']==':'.join((parent.name,u['pool'],u['episode'],u['rx']))
            and meta['protocol_schema']=='p2_min_v1' and meta['phase2_data_status']=='VALIDATED_ONCE'
            and meta['received_count']==read(cap/'manifest.json')['received_count'], 'Wrong parent capsule')
    return cap,old


def stage(cap,old,u,i):
    sid,original = u['splits'][i],u['parent_splits'][i]
    spec = read(old/'splits'/(original+'.json'))
    n,k = SESSIONS[i],u['k']
    require(spec.pop('split_id')==original and spec['capsule_id']==read(old/'manifest.json')['capsule_id']
            and spec['protocol_schema']=='p2_min_v1' and spec['phase2_data_status']=='VALIDATED_ONCE'
            and spec['new_count']==n and spec['k']==k and str(spec['support_seed'])==u['seed_text']
            and spec['receiver']==u['rx'] and spec['physical_pool']==u['pool'] and spec['episode_id']==u['episode'],
            'Mismatched registered prefix')
    spec['capsule_id']=u['capsule_id']
    require(identity(spec)==sid,'Misaligned split identifier')
    names=tuple(spec['registered_classes'])
    ix=np.asarray(spec['support_indices'])
    ids=np.load(cap/'ids.npy',mmap_mode='r',allow_pickle=False)[ix]
    y=np.load(old/'support_labels'/(original+'.npy'),allow_pickle=False)
    require(len(names)==len(set(names))==n+6 and len(ids)==len(set(ids))==k*len(names)
            and np.array_equal(y,np.repeat(np.arange(n+6),k)), 'Wrong support table')
    return dict(spec,split_id=sid),names,ix,ids,y


def query(old,spec):
    ids=split_rows(old,spec)
    require(len(ids)==len(set(ids))==spec['query_count'] and not set(ids).intersection(spec['support_indices']),
            'Support/query overlap or wrong query count')
    return ids


def enroll(cfg,rt,u,cap,old,dest,device,rule):
    iq=np.load(cap/'received.npy',mmap_mode='r',allow_pickle=False)
    prev=None
    support=[]
    states=[]
    total_bytes=0
    for i,n in enumerate(SESSIONS):
        spec,names,ix,ids,y=stage(cap,old,u,i)
        start=len(prev.names) if prev else 0
        offset=len(prev.ids) if prev else 0
        require(list(names[:6])==rt['old_classes'] and (prev is None or
                (prev.names==names[:start] and np.array_equal(prev.ids,ids[:offset]))),'Changed support history')
        tick=perf_counter()
        pair=dual.mapped(*device,iq[ix[offset:]],5)
        feature_s=perf_counter()-tick
        tick=perf_counter()
        state=SharedBudget.extend(prev,u['k'],names[start:],pair,y[offset:],ids[offset:],rule,spec['split_id'])
        fit_s=perf_counter()-tick
        path=dest/f'support-{n}.npz'
        state.save_delta(path,*pair)
        total_bytes+=path.stat().st_size
        write(dest/f'split-{n}.json',spec)
        support.append({k:v for k,v in pair[0].items() if k!='observed_iq'})
        features={k:np.concatenate([d[k] for d in support]) for k in support[0]}
        tick=perf_counter()
        r42=fit_r42(features,y,ids,fixed=rule)
        row=dict(n=n,sid=spec['split_id'],support=len(ids),feature_s=feature_s,fit_s=fit_s,
                 r42_s=perf_counter()-tick,state_bytes=total_bytes)
        states.append((state,r42,spec,row))
        prev=state
        print('REGISTERED',u['pool'],u['rx'],u['k'],n,len(ids),flush=True)
    return states


def predict(cfg,rt,root,u):
    import torch
    reader,bridge,rule=dual._freeze(cfg,rt)
    net=dual.load_pgt2(cfg,rt,'cuda:0',aligned_run=dual.E_RUN)
    probe=np.random.default_rng(0).normal(size=(2,2,256)).astype('float32')
    require(np.allclose(dual.restore(net,probe,2)[:1],dual.restore(net,probe[:1],1),
                        atol=.001,rtol=.001),'Cross-packet coupling')
    print('PGT2_SMOKE_PASS',u['rx'],u['k'],flush=True)
    before=[[v.clone() for v in m.state_dict().values()] for m in (reader,net)]
    cols=head_columns(read(rt['source_contract'])['classes'],rt['old_classes'])
    device=(reader,bridge,net,cols)
    cap,old=task(cfg,rt,root,u)
    dest=leaf(root,u)
    dest.mkdir(parents=True,exist_ok=False)
    states=enroll(cfg,rt,u,cap,old,dest,device,rule)
    single=cfg['solver'] in SINGLE
    ranked=cfg['solver']=='protected_budget'
    if single or ranked:
        wrapped=[]
        for state,ref,spec,row in states:
            t=perf_counter()
            fitted=(protected.ProtectedBudget if ranked else SINGLE[cfg['solver']][0]).prepare(state)
            row['view_fit_s']=perf_counter()-t
            wrapped.append((fitted,ref,spec,row))
        states=wrapped
    # All states are now frozen. Compute the two stateless features of each
    # registered packet once, read only its own rows for a given prefix.
    tick=perf_counter()
    last=query(old,states[-1][2])
    x=np.load(cap/'received.npy',mmap_mode='r',allow_pickle=False)[last]
    features,rho=paired_features(*device,x,rt['batch_size'])
    feature_s=perf_counter()-tick
    lookup={v:i for i,v in enumerate(last)}
    print('FEATURES',u['rx'],u['k'],len(last),flush=True)
    for state,ref,spec,row in states:
        n=row['n']
        names=state.registration.names if single or ranked else state.names
        ids=query(old,spec)
        pos=np.array([lookup[v] for v in ids])
        predictions=[]
        tick=perf_counter()
        for j in range(0,len(ids),128):
            batch=pos[j:j+128]
            a,b=(subset(view,batch) for view in features)
            scores=state.evaluate(a,b)
            f={k:v for k,v in a.items() if k!='observed_iq'}
            scores['R42']=ref.evaluate(f)[0]
            if u['k']==5:
                anchor=state.members[0].pair.raw.methods[-1].anchor
                scores['R13']=anchor.evaluate(f,f['z_id'],f['teacher_probs'])['parallel' if n else 'B_R']
            if j==0:
                one=tuple(subset(view,slice(0,1)) for view in (a,b))
                t=perf_counter()
                result=state.predict_one(*one)
                row['one_s']=perf_counter()-t
                match='rank_direct' if ranked else SINGLE[cfg['solver']][3] if single else 'pooled_direct'
                for key,arm in [('scores',cfg['primary']),('direct',match),('raw','raw'),('restored','pagr')]:
                    require(np.allclose(result[key],scores[arm][0],rtol=1.e-7,atol=1.e-7),
                            'Single-packet inference differs')
            part={}
            for arm in methods(u['k'],cfg):
                v=scores[arm]
                part[arm],part['old_'+arm]=_decisions(v,names)
                if n:
                    part['new_'+arm]=_decisions(v[:,6:],names[6:])[0]+6
            predictions.append(part)
        row['count']=len(ids)
        row['decision_s']=perf_counter()-tick
        with (dest/f'pred-{n}.npz').open('xb') as stream:
            np.savez_compressed(stream,ids=ids,names=names,sid=spec['split_id'],coherence=rho[pos],
                                **{k:np.concatenate([part[k] for part in predictions]) for k in predictions[0]})
        print('PREDICTED',u['pool'],u['rx'],u['k'],n,len(ids),flush=True)
    for model,frozen in zip((reader,net),before,strict=True):
        require(all(torch.equal(a,b) for a,b in zip(model.state_dict().values(),frozen,strict=True)),
                'Frozen front end changed')
    write(dest/'complete.json',dict(rows=[s[-1] for s in states],query_s=feature_s,
          capsule_id=u['capsule_id'],model=cfg['aligned'],seed=cfg['seed'],k=u['k'],
          truth_read=False,query_fit=False,peak_mib=torch.cuda.max_memory_reserved()/2**20))


def verify(cfg,rt,root):
    for u in cfg['units']:
        cap,old=task(cfg,rt,root,u)
        final=leaf(root,u)
        done=read(final/'complete.json')
        require(done['capsule_id']==u['capsule_id'] and done['k']==u['k'] and
                not done['query_fit'] and not done['truth_read'] and done['model']==cfg['aligned']
                and done['seed']==cfg['seed'], 'Different operating conditions')
        for i,(n,row) in enumerate(zip(SESSIONS,done['rows'],strict=True)):
            spec,names,ix,ids,y=stage(cap,old,u,i)
            q=query(old,spec)
            with np.load(final/f'pred-{n}.npz',allow_pickle=False) as f:
                require(str(f['sid'])==row['sid']==spec['split_id'] and n==row['n'] and
                        np.array_equal(q,f['ids']) and np.array_equal(f['names'],names)
                        and len(q)==row['count'], 'Wrong order or prefix')
                for key in methods(u['k'],cfg):
                    for label,lo,hi in [('',0,n+6),('old_',0,6)]+([('new_',6,n+6)] if n else []):
                        a=f[label+key]
                        require(a.shape==q.shape and ((a>=lo)&(a<hi)).all(),'Bad nomination')
                if cfg['solver']=='protected_budget':
                    for protected_key in ('rank_paired','rank_direct','share_old','share_new',
                                          'share_scatter','share_centers'):
                        key='pooled_direct' if protected_key=='rank_direct' else 'pooled'
                        a,b=f[protected_key],f[key]
                        require(np.array_equal(a<6,b<6) and np.array_equal(a[b<6],b[b<6])
                                and np.array_equal(f['old_'+protected_key],f['old_'+key]),
                                'Old identity or protected group decision changed')
                if u['k']<=5:
                    require(np.array_equal(f['pooled'],f['blocks']) and
                            np.array_equal(f['pooled_direct'],f['block_direct']),'Unexpected one-block drift')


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
        live=cfg['solver']=='phase_precision'
        launch(args.config,module=MODULE,verify_rows=verify,live_queue=live,
               native_queue=cfg['solver'] in SINGLE and not live)
    elif args.op=='predict':
        require(0<=args.index<len(cfg['units']) and args.path=='BUDGET','Unknown row')
        predict(cfg,rt,root,cfg['units'][args.index])
    else:
        from .scalr_pooled_score import score
        score(cfg,rt,root)


if __name__=='__main__':
    main()
