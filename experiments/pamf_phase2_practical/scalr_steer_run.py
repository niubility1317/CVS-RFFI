"""Frozen R98 transfer plus support-fitted steering. Query caches are inference-only."""
import argparse
from time import perf_counter
import numpy as np

from . import scalr_transfer_run as src
from .io import read,write,require
from .scalr_dual import inputs,folder
from .scalr_shared_run import context
from .r42_suite_worker import _decisions
from .milkr.scalr_paired_metric import Transfer,project
from .milkr.scalr_pool_steer import Steering,add_evidence


MODULE = 'experiments.pamf_phase2_practical.scalr_steer_run'
CACHE = '20261230-phase2-scalr-transfer-fix-wisig-s2026092701-r99'
BASE = ('R42','R13','raw','pagr','mean','rank','dual','transfer','direct')
ALL = (*BASE,'phase_raw','oldmap','ac_direct','steer','before0','after0','before1','after1')


def check(cfg):
    original = read(src.Path(__file__).parents[2]/'configs/pamf_phase2_scalr_transfer_fix_20261230.json')
    src.check(original)
    require(cfg['cached']==CACHE==original['run_id'] and cfg['paths']==['STEER']
            and cfg['arms']==list(ALL) and cfg['primary']=='steer' and
            all(cfg[k]==original[k] for k in ('parent','parent_commit','seed','source_data','open_source',
                'reference','aligned','shots','alignment','sessions','units','gate','osr','recipe')),
            'Mismatched cached comparison')


def smoke(cfg,rt):
    reader,bridge,rule = src.prev._freeze(cfg,rt)
    net = src.prev.load_pgt2(cfg,rt,'cuda:0',aligned_run=src.prev.E_RUN)
    probe = np.random.default_rng(0).normal(size=(2,2,256)).astype('float32')
    require(np.isfinite(src.prev.restore(net,probe,2)).all(),'Invalid recovery')
    print('PGT2_SMOKE_PASS',flush=True)
    return rule


def fit_prefixes(cfg,rt,cap,u,source,cache,out,rule):
    states,seen,names = [],[],[]
    for n,sid in zip(cfg['sessions'],u['splits'],strict=True):
        tick = perf_counter()
        base = src.enrolled(source,cap,u,n,sid,seen,names)
        code = base.raw.methods[-1]
        names,seen = list(code.names),list(code.ids)
        require(names[:6]==rt['old_classes'] and code.fixed==rule,'Wrong upstream enrollment')
        original = Transfer.load(cache/f'metric-{n}.npz',base)
        load_s = perf_counter()-tick
        tick = perf_counter()
        state = Steering.fit(original,diagnostics=True)
        fit_s = perf_counter()-tick
        dest = out/f'steer-{n}.npz'
        state.save(dest)
        state.spaces['joint'] = Steering.load(dest,original).spaces['joint']
        row = dict(n=n,sid=sid,load_s=load_s,fit_s=fit_s,state_bytes=dest.stat().st_size)
        states.append((state,row))
        print('REGISTERED',n,len(seen),flush=True)
    return states


def enrich(state,iq,ref):
    x = project(iq)
    current = state.spaces['joint']
    logp = current.evidence(x)
    proposed = add_evidence(ref['s_transfer'],logp)
    out = {'steer':proposed,'ac_direct':add_evidence(ref['s_direct'],logp),
           'phase_raw':add_evidence(ref['s_transfer'],current.evidence(x,initial=True)),
           'oldmap':add_evidence(ref['s_transfer'],state.spaces['anchor'].evidence(x))}
    for key,op in state.spaces.items():
        if key.startswith(('before','after')):
            # Evaluate the transport in isolation. No R88 term for these donor folds.
            out[key] = op.evidence(x)
    return out,logp

def forward(cfg,rt,root,u):
    import torch
    rule = smoke(cfg,rt)
    cap = inputs(cfg,rt,root.parent/cfg['reference'],u)
    out = folder(root,u)
    out.mkdir(parents=True,exist_ok=False)
    cache = folder(root.parent/CACHE,u)
    prior = read(cache/'complete.json')
    require(prior['capsule_id']==u['capsule_id'] and prior['model']==cfg['aligned']
            and not prior['query_fit'] and not prior['truth_read'],'Incompatible prior state')
    source = folder(root.parent/cfg['reference'],u)
    states = fit_prefixes(cfg,rt,cap,u,source,cache,out,rule)
    tic = perf_counter()
    if u['scope']=='closed':
        alliq = np.load(cap/'received.npy',mmap_mode='r',allow_pickle=False)
    else:
        with np.load(cap/'query.npz',allow_pickle=False) as z:
            alliq = z['iq']
    query_s = perf_counter()-tic
    print('FEATURES',u['rx'],'frozen inference evidence',flush=True)
    rows = []
    for state,row in states:
        n,sid = row['n'],row['sid']
        ids = src.query_ids(cap,u,sid)
        names = state.parent.base.raw.methods[-1].names
        with np.load(cache/f'pred-{n}.npz',allow_pickle=False) as prev:
            require(np.array_equal(ids,prev['ids']) and np.array_equal(names,prev['names'])
                    and str(prev['sid'])==sid,'Wrong inference cache')
            arrays = {prefix+a:prev[prefix+a] for a in BASE
                      for prefix in (('','old_','new_') if n else ('','old_'))}
            ref = {k:prev[k] for k in ('s_transfer','s_direct')}
        raw = alliq[ids] if u['scope']=='closed' else alliq
        assert len(raw)==len(ids)
        tic = perf_counter()
        values = []
        for j in range(0,len(ids),256):
            piece = raw[j:j+256]
            block = {k:v[j:j+256] for k,v in ref.items()}
            score,signal = enrich(state,piece,block)
            if not j:
                start=perf_counter()
                check_one = state.spaces['joint'].evidence(project(piece[:1]))
                row['one_s'] = perf_counter()-start
                require(np.allclose(check_one,signal[:1],atol=1.e-8)
                        and np.allclose(add_evidence(block['s_transfer'][:1],check_one),
                                        score['steer'][:1],atol=1.e-8),'Record coupling')
            output = dict(s_steer=score['steer'],s_ac_direct=score['ac_direct'],phase_match=signal)
            for a,s in score.items():
                output[a],output['old_'+a] = _decisions(s,names)
                if n:
                    output['new_'+a] = _decisions(s[:,6:],names[6:])[0]+6
            values.append(output)
        arrays.update({k:np.concatenate([b[k] for b in values]) for k in values[0]})
        row['decision_s'] = perf_counter()-tic
        if u['scope']=='open':
            with np.load(root.parent/cfg['osr']/'osr'/f'choices-{n+6}.npz',allow_pickle=False) as tab:
                arrays.update(src.bind_osr(tab,ids,names,sid,arrays,cfg['gate'],arms=ALL))
        with (out/f'pred-{n}.npz').open('xb') as fh:
            np.savez(fh,ids=ids,sid=sid,names=names,**arrays)
        rows.append(row)
        print('PREDICTED',u['rx'],n,len(ids),flush=True)
    write(out/'complete.json',dict(rows=rows,query_s=query_s,capsule_id=u['capsule_id'],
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
    require(src.Path(rt['data_root']).name==src.prev.LEGACY,'Source mismatch')
    if args.op=='launch':
        from .scalr_shared_dispatch import launch
        launch(args.config,module=MODULE,verify_rows=src.verify)
    elif args.op=='predict':
        require(args.path=='STEER' and 0<=args.index<len(cfg['units']),'Wrong dispatch')
        forward(cfg,rt,root,cfg['units'][args.index])
    else:
        from .scalr_transfer_score import score
        score(cfg,rt,root)


if __name__=='__main__':
    main()
