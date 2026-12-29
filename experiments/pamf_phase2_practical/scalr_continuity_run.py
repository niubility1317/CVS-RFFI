"""R101. Freeze both recommendations before binding the existing independent verifier."""
import argparse
from pathlib import Path
from time import perf_counter
import numpy as np

from . import scalr_transfer_run as src, scalr_steer_run as angle
from .scalr_dual import folder,inputs
from .io import read,write,require
from .scalr_shared_run import context
from .milkr.scalr_paired_metric import Transfer,views,selections,similarity
from .milkr.scalr_pool_steer import Steering
from .milkr.scalr_continuity import Continuity
from .r42_suite_worker import _decisions

MODULE = 'experiments.pamf_phase2_practical.scalr_continuity_run'
PRIOR = '20261230-phase2-scalr-steer-wisig-s2026092701-r100'
BASE = (*angle.BASE,'ac_direct','steer')
ALL = (*BASE,'recovered_metric','reclaim','native','gentle','continuity',
       'before0','after0','before1','after1')


def check(cfg):
    baseline = read(Path(__file__).parents[2]/'configs/pamf_phase2_scalr_steer_20261230.json')
    angle.check(baseline)
    require(cfg['prior']==PRIOR==baseline['run_id'] and cfg['paths']==['CONTINUITY']
            and cfg['arms']==list(ALL) and cfg['primary']=='continuity' and
            all(cfg[k]==baseline[k] for k in ('parent','parent_commit','seed','source_data','open_source',
                'reference','aligned','shots','alignment','sessions','units','gate','osr','cached','recipe')),
            'Wrong pairing or source version')


def fit(cfg,rt,cap,u,d0,d1,d2,out,rule):
    seen,names,states = [],[],[]
    for n,sid in zip(cfg['sessions'],u['splits'],strict=True):
        tick = perf_counter()
        base = src.enrolled(d0,cap,u,n,sid,seen,names)
        h = base.raw.methods[-1]
        names,seen = list(h.names),list(h.ids)
        require(names[:6]==rt['old_classes'] and h.fixed==rule,'Wrong source')
        metric = Transfer.load(d1/f'metric-{n}.npz',base)
        prior = Steering.load(d2/f'steer-{n}.npz',metric)
        loading = perf_counter()-tick
        tick = perf_counter()
        state = Continuity.fit(prior)
        elapsed = perf_counter()-tick
        path = out/f'continuity-{n}.npz'
        state.save(path)
        loaded = Continuity.load(path,prior)
        ablate = {k:Continuity.fit(prior,donors=mask).restored
                  for k,mask in selections(h.y,6) if k.startswith(('before','after'))}
        row = dict(n=n,sid=sid,load_s=loading,fit_s=elapsed,state_bytes=path.stat().st_size)
        states.append((loaded,row,ablate))
        print('REGISTERED',n,len(seen),flush=True)
    return states


def read_features(d,cap,u,ids):
    with np.load(d/'query_views.npz',allow_pickle=False) as z:
        require(str(z['capsule_id'])==u['capsule_id'] and np.array_equal(z['ids'],ids),
                'Incompatible inference-only views')
        a,b = [{k[len(prefix):]:z[k] for k in z.files if k.startswith(prefix)}
               for prefix in ('raw_','rec_')]
    if u['scope']=='closed':
        iq = np.load(cap/'received.npy',mmap_mode='r',allow_pickle=False)[ids]
    else:
        with np.load(cap/'query.npz',allow_pickle=False) as q:
            require(set(q)=={'iq','ids'} and np.array_equal(q['ids'],ids),'Wrong observation')
            iq = q['iq']
    require(iq.shape==(len(ids),2,256) and a.keys()==b.keys()
            and all(len(v)==len(ids) for v in [*a.values(),*b.values()]),'Missing evidence')
    return dict(a,observed_iq=iq),dict(b,observed_iq=iq)


def references(d1,d2,n,sid,ids,names,arms=BASE):
    with np.load(d1/f'pred-{n}.npz',allow_pickle=False) as orig, \
         np.load(d2/f'pred-{n}.npz',allow_pickle=False) as cache:
        for z in (orig,cache):
            require(str(z['sid'])==sid and np.array_equal(z['ids'],ids)
                    and np.array_equal(z['names'],names),'Mismatched frozen inference inputs')
        arr = {k+a:cache[k+a] for k in (('','old_','new_') if n else ('','old_')) for a in arms}
        evidence = {k:orig[k] for k in ('s_raw','s_pagr','s_transfer','s_direct')}
        evidence.update({k:cache[k] for k in ('s_ac_direct','s_steer','phase_match')})
    return arr,evidence


def bind_pair(g0,g1,reference,proposed):
    """Integration controls. Both scorings are post-nomination; no support or classifier updates."""
    return dict(reference_membership=(proposed,g0),
                verified_switch=(np.where((g0>=0)&(g1>=0),proposed,reference),g0),
                both_required=(proposed,np.minimum(g0,g1)))


def add_verifier(cfg,root,n,ids,names,sid,arr,arms):
    with np.load(root.parent/cfg['osr']/'osr'/f'choices-{n+6}.npz',allow_pickle=False) as table:
        arr.update(src.bind_osr(table,ids,names,sid,arr,cfg['gate'],arms=arms))
    key = cfg['primary']
    for variant,(who,gate) in bind_pair(arr['gate_raw'],arr['gate_'+key],arr['raw'],arr[key]).items():
        arr['choice_'+variant] = who
        arr['score_'+variant] = gate

def forward(cfg,rt,root,u):
    import torch
    rule = angle.smoke(cfg,rt)
    cap = inputs(cfg,rt,root.parent/cfg['reference'],u)
    d0,d1,d2 = [folder(root.parent/cfg[k],u) for k in ('reference','cached','prior')]
    out = folder(root,u)
    out.mkdir(parents=True,exist_ok=False)
    for d in (d0,d1,d2):
        meta = read(d/'complete.json')
        require(meta['capsule_id']==u['capsule_id'] and not meta['truth_read']
                and not meta['query_fit'] and meta['model']==cfg['aligned'],'Unmatched parent')
    states = fit(cfg,rt,cap,u,d0,d1,d2,out,rule)
    tick = perf_counter()
    allids = src.query_ids(cap,u,u['splits'][-1])
    lookup = {v:j for j,v in enumerate(allids)}
    features = read_features(d1,cap,u,allids)
    shared = perf_counter()-tick
    print('FEATURES',u['rx'],len(allids),flush=True)
    rows = []
    for state,row,ablate in states:
        n,sid = row['n'],row['sid']
        names = state.previous.parent.base.raw.methods[-1].names
        ids = src.query_ids(cap,u,sid)
        pos = np.asarray([lookup[i] for i in ids],int)
        arr,evidence = references(d1,d2,n,sid,ids,names)
        blocks = []
        tick = perf_counter()
        for j in range(0,len(ids),256):
            idx = pos[j:j+256]
            f = [{k:v[idx] for k,v in features_one.items()} for features_one in features]
            incoming = {k:v[j:j+256] for k,v in evidence.items()}
            x,r,p = views(*f)
            scores,aux = state.evaluate(x,r,p,incoming)
            cross = similarity(p,state.previous.parent.enrolled[2])
            scores.update({k:metric.evidence(cross) for k,metric in ablate.items()})
            if not j:
                t = perf_counter()
                one = state.predict_one(*[{k:v[:1] for k,v in side.items()} for side in f])
                row['one_s'] = perf_counter()-t
                require(np.allclose(one['scores'],scores['continuity'][0],rtol=1e-7,atol=1e-7)
                        and np.allclose(one['direct'],scores['native'][0],rtol=1e-7,atol=1e-7)
                        and np.allclose(one['distances'],aux['distance'][0],rtol=1e-7,atol=1e-7),
                        'Reloaded single-packet prediction differs')
            block = dict(s_continuity=scores['continuity'],s_native=scores['native'],**aux)
            for key,s in scores.items():
                block[key],block['old_'+key] = _decisions(s,names)
                if n:
                    block['new_'+key] = _decisions(s[:,6:],names[6:])[0]+6
            blocks.append(block)
        row['decision_s'] = perf_counter()-tick
        arr.update({k:np.concatenate([b[k] for b in blocks]) for k in blocks[0]})
        if u['scope']=='open':
            add_verifier(cfg,root,n,ids,names,sid,arr,ALL)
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
        require(args.path=='CONTINUITY' and 0<=args.index<len(cfg['units']),'Wrong dispatch')
        forward(cfg,rt,root,cfg['units'][args.index])
    else:
        from .scalr_transfer_score import score
        score(cfg,rt,root)


if __name__=='__main__':
    main()
