"""SCALR K5 cross-pool confirmation with a second frozen PAMF reader. Closed only."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter
import numpy as np

from . import scalr_dual as dual, scalr_transfer_run as base
from .io import read, write, require
from .milkr.prior_fusion import head_columns
from .milkr.scalr_paired_metric import Transfer, views
from .milkr.scalr_pool_steer import Steering, add_evidence
from .milkr.scalr_continuity import Continuity
from .milkr.scalr_trust import Trust, combine
from .milkr.scalr_stacking import Stacking, apply
from .milkr.scalr_memory import Memory
from .r42_suite_worker import _decisions
from .scalr_registration import Registration
from .scalr_shared_run import context
from .scalr_paired_handoff import load


MODULE = 'experiments.pamf_phase2_practical.scalr_cross_pool'
ARMS = ('R42','R13','raw','pagr','mean','dual','direct','transfer','anchor','ac_direct','steer',
        'native','continuity','trust_old','trust','stack_old','stack_direct','stack','mem_direct','memory','before0','after0','before1','after1')
RECEIVERS = ('2-1','20-1','7-14','7-7','8-8')


def check(cfg):
    ref = read(Path(__file__).parents[2]/'configs/pamf_phase2_scalr_trust_20261230.json')
    require(cfg['solver']=='scalr_cross_pool' and cfg['paths']==['PAIR'] and
            cfg['arms']==list(ARMS) and cfg['primary'] in ('continuity','trust','stack','memory') and
            cfg['seed']==2026092702 and cfg['gate']=='disabled' and
            all(cfg[k]==ref[k] for k in ('parent','parent_commit','source_data','aligned',
                'shots','alignment','sessions','recipe')), 'Wrong confirmation protocol')
    units = cfg['units']
    require([(q['pool'],q['rx']) for q in units]==[(p,r) for p in ('P02','P03') for r in RECEIVERS],
            'Wrong pool or receiver matrix')
    for u in units:
        require(u['episode']=='MIX02' and u['scope']=='closed' and u['mode']=='aligned' and
                u['capsule_id']==':'.join((cfg['run_id'],u['pool'],u['episode'],u['rx'])) and
                len(u['splits'])==len(u['parent_splits'])==4 and
                len(set(u['splits']+u['parent_splits']))==8, 'Mismatched confirmation prefix')


def leaf(root,u):
    return dual.folder(root/u['pool'],u)


def support(cap,u,sid,n,names,seen):
    """Load only the just-arrived physical records and verify continuity of IDs and names."""
    s = read(cap/'splits'/(sid+'.json'))
    require(s['k']==5 and s['new_count']==n and s['split_id']==sid and
            s['protocol_schema']=='p2_min_v1' and s['phase2_data_status']=='VALIDATED_ONCE'
            and s['capsule_id']==u['capsule_id'], 'Invalid support handle')
    order = s['registered_classes']
    ix = np.asarray(s['support_indices'])
    y = np.load(cap/'support_labels'/(sid+'.npy'),allow_pickle=False)
    ids = np.load(cap/'ids.npy',mmap_mode='r',allow_pickle=False)[ix]
    require(len(order)==6+n==len(set(order)) and len(ids)==5*len(order)==len(set(ids))
            and np.array_equal(y,np.repeat(np.arange(len(order)),5))
            and names==order[:len(names)] and seen==ids[:len(seen)].tolist(), 'Invalid prefix history')
    iq = np.load(cap/'received.npy',mmap_mode='r',allow_pickle=False)[ix[len(seen):]]
    return order,ids.tolist(),y[len(seen):],iq


def register(cfg,rt,u,cap,out,reader,bridge,net,rule):
    names,seen,states = [],[],[]
    columns = head_columns(read(rt['source_contract'])['classes'],rt['old_classes'])
    pair = None
    for n,sid in zip(cfg['sessions'],u['splits'],strict=True):
        tic = perf_counter()
        order,ids,y,x = support(cap,u,sid,n,names,seen)
        require(order[:6]==rt['old_classes'], 'Wrong old group')
        a,b = dual.mapped(reader,bridge,net,columns,x,5)
        feature_s = perf_counter()-tic
        tick = perf_counter()
        def enroll(prior,kind,feat):
            version = 'aligned/'+kind+'/'+sid
            if prior is None:
                return Registration.start(order,feat,y,ids,path=kind,version=version,
                                          fixed=rule,readout='neighbor')
            return prior.append(order[len(names):],feat,y,ids[len(seen):],version=version)
        raw = enroll(pair.raw if pair else None,'S0Q0',a)
        rec = enroll(pair.restored if pair else None,'PGT2_F',b)
        pair = dual.Dual.fit(raw,rec,False)
        names,seen = order,ids
        parent_s = perf_counter()-tick
        h = raw.methods[-1]
        tick = perf_counter()
        ref = base.fit_r42(h.features,h.y,np.asarray(h.ids),fixed=rule)
        ref_s = perf_counter()-tick
        tick = perf_counter()
        tr = Transfer.fit(pair,False)
        steering = Steering.fit(tr)
        model = Continuity.fit(steering)
        final = Trust.fit(model)
        stacked = Stacking.fit(final)
        if not n:
            initial = stacked.weight.copy()
        elapsed = perf_counter()-tick
        # Separate diagnostics. The tested identity is absent from both donor estimates.
        diagnostic = Transfer.fit(pair,True)
        old = Trust.fit(model,h.y<6)
        pair.save(out,n)
        tr.save(out/f'metric-{n}.npz')
        steering.save(out/f'steer-{n}.npz')
        model.save(out/f'continuity-{n}.npz')
        final.save(out/f'trust-{n}.npz')
        stacked.save(out/f'stack-{n}.npz')
        Memory(stacked).save(out/f'memory-{n}.npz')
        costs = dict(n=n,sid=sid,feature_s=feature_s,parent_s=parent_s,r42_s=ref_s,fit_s=elapsed,
                     state_bytes=sum(f.stat().st_size for f in out.rglob('*.npz')),
                     paired_weight=final.weight,old_weight=old.weight,
                     raw_coef=float(stacked.weight[0]),pagr_coef=float(stacked.weight[1]))
        states.append((costs,diagnostic,ref,model,final.weight,old.weight,stacked,initial))
        print('REGISTERED',u['pool'],u['rx'],n,len(ids),flush=True)
    return states


def infer(state,a,b):
    _,diagnostic,ref,model,w,v,stacked,initial = state
    scores,distance = base.infer(diagnostic,ref,a,b)
    x,r,p = views(a,b)
    phase = model.previous.spaces['joint'].evidence(x)
    scores.update(steer=add_evidence(scores['transfer'],phase),
                  ac_direct=add_evidence(scores['direct'],phase))
    incoming = {'s_'+k:scores[k] for k in ('steer','ac_direct','raw','pagr')}
    nxt,_ = model.evaluate(x,r,p,incoming)
    scores.update(nxt)
    scores['trust'] = combine(nxt['native'],nxt['continuity'],w)
    scores['trust_old'] = combine(nxt['native'],nxt['continuity'],v)
    r,p = scores['raw'],scores['pagr']
    scores['stack'] = apply(scores['trust'],stacked.weight,r,p)
    scores['stack_direct'] = apply(nxt['native'],stacked.direct,r)
    scores['stack_old'] = apply(scores['trust'],initial,r,p)
    news,_ = Memory(stacked).evaluate(a,b,scores['stack'],scores['stack_direct'],nxt['continuity'],nxt['native'])
    scores.update(news)
    return scores,distance


def paired_features(reader,bridge,net,cols,x,batch):
    """Keep physical observations raw. Magnitude-normalized coherence is a diagnostic only."""
    f = dual.mapping(reader,bridge,None,cols,x,batch,include_wave=True)
    restored = dual.restore(net,x,batch)
    g = dual.mapping(reader,bridge,None,cols,restored,batch,include_wave=False)
    g['observed_iq'] = x
    q,z = (v[:,0].astype(np.float64)+1j*v[:,1] for v in (x,restored))
    denom = np.linalg.norm(q,axis=1)*np.linalg.norm(z,axis=1)
    require(np.all(denom>1.e-12),'Degenerate waveform')
    coherence = (abs((q.conj()*z).sum(1))/denom).clip(0.,1.)
    require(np.isfinite(coherence).all(), 'Invalid agreement')
    return (f,g),coherence


def predict(cfg,rt,root,u,index,config):
    import torch
    reader,bridge,rule = dual._freeze(cfg,rt)
    net = dual.load_pgt2(cfg,rt,'cuda:0',aligned_run=dual.E_RUN)
    probe = np.random.default_rng(0).normal(size=(2,2,256)).astype('float32')
    require(np.allclose(dual.restore(net,probe,2)[:1],dual.restore(net,probe[:1],1),
                        atol=.001,rtol=.001),'Cross-packet coupling')
    print('PGT2_SMOKE_PASS',u['rx'],flush=True)
    before = [[v.clone() for v in m.state_dict().values()] for m in (reader,net)]
    subprocess.run([sys.executable,'-u','-m',MODULE,'build','--config',config,'--index',str(index)],
                   env=dict(os.environ,CUDA_VISIBLE_DEVICES=''),check=True)
    cap = dual.inputs(cfg,rt,root,u)
    out = leaf(root,u)
    out.mkdir(parents=True,exist_ok=False)
    states = register(cfg,rt,u,cap,out,reader,bridge,net,rule)
    tic = perf_counter()
    spec = read(cap/'splits'/(u['splits'][-1]+'.json'))
    ids = base.query_ids(cap,u,u['splits'][-1])
    require(len(ids)==len(set(ids))==spec['query_count'] and
            not set(ids).intersection(spec['support_indices']), 'Support crossed into inference')
    cols = head_columns(read(rt['source_contract'])['classes'],rt['old_classes'])
    x = np.load(cap/'received.npy',mmap_mode='r',allow_pickle=False)[ids]
    views_all,coherence = paired_features(reader,bridge,net,cols,x,rt['batch_size'])
    query_s = perf_counter()-tic
    print('FEATURES',u['rx'],len(ids),flush=True)
    index = {v:j for j,v in enumerate(ids)}
    rows = []
    for state in states:
        row = state[0]
        n,sid = row['n'],row['sid']
        names = state[1].base.raw.methods[-1].names
        q = base.query_ids(cap,u,sid)
        pos = np.asarray([index[i] for i in q])
        blocks = []
        tic = perf_counter()
        for j in range(0,len(q),rt['decision_batch']):
            ix = pos[j:j+rt['decision_batch']]
            f = [{k:v[ix] for k,v in side.items()} for side in views_all]
            scores,distance = infer(state,*f)
            if not j:
                restored = load(out,out,n=n,split_id=sid,steering_dir=out,continuity_dir=out,trust_dir=out,stack_dir=out,memory_dir=out)
                sample = [{k:v[:1] for k,v in side.items()} for side in f]
                t = perf_counter()
                one = restored.predict_one(*sample)
                row['one_s'] = perf_counter()-t
                for key,arm in [('scores','memory'),('parent_scores','stack'),('seed_scores','trust'),('paired_scores','continuity'),
                                ('direct','mem_direct'),('raw','raw'),('restored','pagr')]:
                    require(np.allclose(one[key],scores[arm][0],atol=1.e-7,rtol=1.e-7),
                            'Single packet disagrees with frozen bank')
                require(np.allclose(one['distances'],distance[0],atol=1.e-7,rtol=1.e-7),'Wrong distance')
            part = {}
            for key in ARMS:
                v = scores[key]
                part[key],part['old_'+key] = _decisions(v,names)
                if n:
                    part['new_'+key] = _decisions(v[:,6:],names[6:])[0]+6
            blocks.append(part)
        row['decision_s'] = perf_counter()-tic
        with (out/f'pred-{n}.npz').open('xb') as dest:
            np.savez_compressed(dest,ids=q,names=names,sid=sid,coherence=coherence[pos],
                                **{k:np.concatenate([b[k] for b in blocks]) for k in blocks[0]})
        rows.append(row)
        print('PREDICTED',u['pool'],u['rx'],n,len(q),flush=True)
    for model,frozen in zip((reader,net),before,strict=True):
        require(all(torch.equal(a,b) for a,b in zip(model.state_dict().values(),frozen,strict=True)),
                'Frozen front end changed')
    write(out/'complete.json',dict(rows=rows,query_s=query_s,capsule_id=u['capsule_id'],
        model=cfg['aligned'],seed=cfg['seed'],truth_read=False,query_fit=False,
        peak_mib=torch.cuda.max_memory_reserved()/2**20))


def verify(cfg,rt,root):
    for u in cfg['units']:
        cap = dual.inputs(cfg,rt,root,u)
        d = leaf(root,u)
        meta = read(d/'complete.json')
        require(not meta['query_fit'] and not meta['truth_read'] and meta['model']==cfg['aligned']
                and meta['capsule_id']==u['capsule_id'] and meta['seed']==cfg['seed'], 'Wrong run')
        for n,sid,row in zip(cfg['sessions'],u['splits'],meta['rows'],strict=True):
            names = read(cap/'splits'/(sid+'.json'))['registered_classes']
            q = base.query_ids(cap,u,sid)
            with np.load(d/f'pred-{n}.npz',allow_pickle=False) as z:
                require(sid==row['sid']==str(z['sid']) and row['n']==n and
                        np.array_equal(q,z['ids']) and np.array_equal(z['names'],names),'Wrong roster')
                require(z['coherence'].shape==q.shape and np.isfinite(z['coherence']).all(),'Missing diagnostic')
                for a in ARMS:
                    for prefix,lo,hi in ([('',0,n+6),('old_',0,6)]+([('new_',6,n+6)] if n else [])):
                        v = z[prefix+a]
                        require(v.shape==q.shape and ((v>=lo)&(v<hi)).all(),'Missing nomination')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('op',choices=['launch','build','predict','score'])
    parser.add_argument('--config',required=True)
    parser.add_argument('--index',type=int)
    parser.add_argument('--path')
    args = parser.parse_args()
    cfg,rt,root = context(args.config)
    check(cfg)
    require(Path(rt['data_root']).name==cfg['source_data']==dual.LEGACY,'Wrong source episode')
    if args.op=='launch':
        from .scalr_shared_dispatch import launch
        launch(args.config,module=MODULE,verify_rows=verify)
    elif args.op=='score':
        from .scalr_transfer_score import score
        score(cfg,rt,root,fresh=True)
    else:
        require(0<=args.index<len(cfg['units']), 'Wrong row')
        u = cfg['units'][args.index]
        if args.op=='build':
            from .scalr_dual_build import build
            build(cfg,rt,root,u)
        else:
            require(args.path=='PAIR','Wrong route')
            predict(cfg,rt,root,u,args.index,args.config)


if __name__=='__main__':
    main()
