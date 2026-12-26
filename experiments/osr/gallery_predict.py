"""Reuse the original R42 candidate exactly. Only verification evidence is new."""
import os
import sys
from time import perf_counter

import numpy as np

from experiments.pamf_phase2_practical.io import read,require,write
from experiments.pamf_phase2_practical.scalr_pilot import runtime, _freeze
from experiments.pamf_phase2_practical.r42_suite_worker import orbit_features, _restore, array_bytes, head_columns
from experiments.pamf_phase2_practical.features import load_G
from .predict import take, check


def candidate(file,ids,sid,n):
    with np.load(file,allow_pickle=False) as f:
        require(str(f['split'])==sid and np.array_equal(f['ids'],ids)
                and f['logits'].shape==(len(ids),n),'Prior prediction ID, class count or stage mismatch')
        return f['y'],f['logits'],f['nearest']


def run(path,config):
    import torch
    cfg,rt,root = runtime(config)
    require(path in cfg['paths'] and cfg['verifier'] in ('gallery','expansion','transfer','representation','exposure','contrast','paired','preamble','drift','tails','response','rival','fusion','quality','shared_negative','transition','cohort'),'Wrong path or method')
    params = None
    fused = cfg['verifier'] in ('fusion','quality','shared_negative','transition','cohort')
    if fused:
        if cfg['verifier']=='cohort':
            from .cohort import Cohort as Model,extract as dual_features,ARMS
        elif cfg['verifier']=='transition':
            from .transition import Transition as Model,extract as dual_features,ARMS
        elif cfg['verifier']=='shared_negative':
            from .shared_negative import SharedNegative as Model,extract as dual_features,ARMS
        elif cfg['verifier']=='quality':
            from .quality import Quality as Model,extract as dual_features,ARMS
        else:
            from .fusion import Fusion as Model,extract as dual_features,ARMS
        source_root = root.parent/cfg['fusion_ref'] if cfg['verifier'] in ('transition','cohort') else root
        expected_model = 'fusion' if cfg['verifier'] in ('transition','cohort') else cfg['verifier']
        folder = source_root/'source-paired'
        trained = read(folder/'frozen.json')
        require(path=='dura' and trained['path']=='paired' and trained['model']==expected_model
                and trained['seed']==cfg['pair_seed'] and trained['source']==cfg['source_bank']
                and trained['parent']==cfg['parent'] and trained['holdout_rx_index']==8
                and trained['fit_probes']==6912 and not trained['OE_TX_read']
                and trained['target_reads']==trained['query_reads']==0
                and trained['OE_rows']==(1728 if cfg['verifier']=='shared_negative' else 0),
                'Incompatible joint verifier')
        with np.load(folder/'basis.npz',allow_pickle=False) as f:
            params = dict(f)
    elif cfg['verifier']=='tails':
        from .tails import Tail as Model,features,ARMS
        folder = root.parent/cfg['drift_parent']/('source-'+path)
        trained = read(folder/'frozen.json')
        require(trained['model']=='preamble' and trained['source']==cfg['source_bank']
                and trained['parent']==cfg['parent'] and trained['path']==path
                and trained['seed']==cfg['pair_seed'] and trained['fit_probes']==6912
                and trained['query_reads']==trained['target_reads']==0 and not trained['OE_TX_read']
                and trained['holdout_rx_index']==8,'Incompatible frozen preamble source')
        with np.load(folder/'basis.npz',allow_pickle=False) as f:
            params = dict(f)
    elif cfg['verifier']=='paired':
        from .paired import Paired as Model, ARMS
        from .expansion import features
        params = {}
        for key in ('r05','r08'):
            ref = cfg['sources'][key]
            folder = root.parent/ref['run_id']/('source-'+path)
            trained = read(folder/'frozen.json')
            require(trained['path']==path and trained['seed']==ref['seed']
                    and trained['steps']==ref['steps'] and trained['parent']==cfg['parent']
                    and trained['target_reads']==trained['query_reads']==0 and trained['L_s_rows']==1728,
                    'Incompatible frozen verifier')
            if key=='r08':
                require(not trained['OE_TX_read'] and trained['source']==ref['source_bank']
                        and trained['OE_rows']==1728,'Wrong auxiliary source')
            with np.load(folder/'pair.npz',allow_pickle=False) as f:
                params.update({key+'_'+k:f[k] for k in f.files})
    elif cfg['verifier'] in ('contrast','preamble','drift','response','rival'):
        if cfg['verifier']=='rival':
            from .rival import Rival as Model,extract as response_features,ARMS
        elif cfg['verifier']=='response':
            from .response import Response as Model,extract as response_features,ARMS
        elif cfg['verifier']=='drift':
            from .drift import Drift as Model,features,ARMS
        elif cfg['verifier']=='preamble':
            from .preamble import Preamble as Model,features,ARMS
        else:
            from .contrast_space import ContrastSpace as Model, ARMS
            from .expansion import features
        folder = root/('source-'+path)
        trained = read(folder/'frozen.json')
        require(trained['source']==cfg['source_bank'] and trained['seed']==cfg['pair_seed']
                and trained['path']==path and trained['parent']==cfg['parent'] and not trained['OE_TX_read']
                and trained['query_reads']==trained['target_reads']==0,'Wrong contrast source or phase')
        if cfg['verifier']=='preamble':
            require(trained['model']=='preamble' and trained['fit_probes']==6912
                    and trained['holdout_rx_index']==8,'Wrong preamble model')
        if cfg['verifier'] in ('response','rival'):
            require(trained['model']==cfg['verifier'] and trained['fit_probes']==6912
                    and trained['holdout_rx_index']==8 and trained['OE_rows']==0,'Wrong response model')
        if cfg['verifier']=='drift':
            require(trained['model']=='drift' and trained['inherited']==cfg['drift_parent']
                    and trained['holdout_rx_index']==8 and trained['L_s_rows']==1728,'Wrong drift model')
        with np.load(folder/'basis.npz',allow_pickle=False) as a:
            params = dict(a)
    elif cfg['verifier']=='representation':
        from .channel_repr import Representation as Model, Extract, ARMS
        folder = root/('source-'+path)
        trained = read(folder/'frozen.json')
        require(trained['path']==path and trained['seed']==cfg['repr_seed'] and trained['steps']==cfg['steps']
                and trained['target_reads']==trained['query_reads']==0 and trained['parent']==cfg['parent'],
                'Wrong representation provenance')
        features = Extract(folder)
    elif cfg['verifier'] in ('exposure','transfer'):
        if cfg['verifier']=='exposure':
            from .exposure import Exposure as Model,features,ARMS
        else:
            from .transfer import Transfer as Model,features,ARMS
        folder = root/('source-'+path)
        trained = read(folder/'frozen.json')
        require(trained['path']==path and trained['seed']==cfg['pair_seed'] and trained['steps']==cfg['steps']
                and trained['target_reads']==trained['query_reads']==0 and trained['parent']==cfg['parent'],
                'Wrong pair-model provenance')
        if cfg['verifier']=='exposure':
            require(trained['source']==cfg['source_bank'] and not trained['OE_TX_read'],'Wrong OE permission')
        with np.load(folder/'pair.npz',allow_pickle=False) as frozen:
            params = dict(frozen)
    elif cfg['verifier']=='expansion':
        from .expansion import Expansion as Model,features,ARMS
    else:
        from .gallery import Gallery as Model,views,ARMS
        def features(mapped,orbit,iq):
            return views(mapped,orbit)
    out = root/path
    out.mkdir()
    print('WORKER',os.getpid(),os.getcwd(),os.environ['CUDA_VISIBLE_DEVICES'],path,flush=True)
    reader,bridge,_ = _freeze(cfg,rt)
    engine = load_G(rt,'cuda:0') if path=='dura' else None
    columns = head_columns(read(rt['source_contract'])['classes'],rt['old_classes'])
    def encoder(iq,restored=engine is not None):
        f,_ = orbit_features(reader,iq,'cuda:0',cfg['batch'],True)
        return bridge.transform(f,restored=restored,old_columns=columns),f
    def extract(iq):
        if fused:
            input_copy = iq.copy()
            restored = _restore(engine,iq,'cuda:0',cfg['batch'],True)
            return dual_features(input_copy,restored,encoder)
        if engine is not None:
            iq = _restore(engine,iq,'cuda:0',cfg['batch'],True)
        if cfg['verifier'] in ('response','rival'):
            return response_features(iq,encoder)
        return features(*encoder(iq),iq)

    probe = np.random.default_rng(90).normal(size=(2,2,256)).astype('f')
    require(np.isfinite(extract(probe)).all(), 'Path smoke failed')
    print('PATH_SMOKE_PASS',path,flush=True)
    prior = root.parent/cfg['reference_run']
    cap = prior/'capsule'
    check(read(cap/'manifest.json'),cfg)
    done = read(prior/path/'complete.json')
    require(done['path']==path and done['model_seed']==cfg['seed'] and done['parent']==cfg['parent']
            and not done['query_fit'] and not done['truth_read'],'Wrong candidate reference')
    if fused:
        raw_ref = read(prior/'raw/complete.json')
        require(raw_ref['path']=='raw' and raw_ref['model_seed']==cfg['seed']
                and raw_ref['parent']==cfg['parent'] and not raw_ref['query_fit'] and not raw_ref['truth_read'],
                'Incompatible raw candidate')
        (root/'raw').mkdir()
    ids,names,records = [],[],[]
    qids = verifier = None
    for n,sid in zip(cfg['stages'],cfg['splits'],strict=True):
        start = len(names)
        with np.load(cap/(sid+'.npz'),allow_pickle=False) as batch:
            new_ids,new_names,iq = take(batch,cfg,sid,start,n,ids)
        ids.extend(new_ids)
        names.extend(new_names)
        require(names[:6]==rt['old_classes'] and len(set(names))==n, 'Class order mismatch')
        t0 = perf_counter()
        f = extract(iq)
        t1 = perf_counter()
        init = {'params':params} if not start and params is not None else {}
        verifier = Model.register(f.reshape(n-start,cfg['shots'],*f.shape[1:]),verifier,**init)
        t2 = perf_counter()
        verifier.save(out/f'verifier-{n}.npz')
        verifier = Model.load(out/f'verifier-{n}.npz')
        times = []
        for _ in range(12):
            t = perf_counter()
            verifier.verify_one(extract(probe[:1])[0],0)
            torch.cuda.synchronize()
            times.append(1000*(perf_counter()-t))
        print('FROZEN',path,n,round(t2-t0,3),flush=True)
        if qids is None:
            with np.load(cap/'query.npz',allow_pickle=False) as q:
                require(set(q)=={'ids','iq'}, 'Unexpected query field')
                qids = q['ids']
                require(len(set(qids))==len(qids)==len(q['iq']), 'Repeated query ID')
                tic = perf_counter()
                qfeat = extract(q['iq'])
                qsecs = perf_counter()-tic
        require(not set(qids)&set(ids), 'Support and query overlap')
        y,z,d = candidate(prior/path/f'pred-{n}.npz',qids,sid,n)
        tic = perf_counter()
        parts = [verifier.scores(qfeat[i:i+128]) for i in range(0,len(qids),128)]
        s,ev = [np.concatenate(p) for p in zip(*parts)]
        infer = perf_counter()-tic
        require(s.shape==(len(qids),len(ARMS)) and np.isfinite(s).all(), 'Missing evidence')
        with (out/f'pred-{n}.npz').open('xb') as file:
            np.savez(file,ids=qids,y=y,score=s,evidence=ev,logits=z,nearest=d,arms=ARMS,split=sid)
        if fused:
            yr,zr,dr = candidate(prior/'raw'/f'pred-{n}.npz',qids,sid,n)
            with (root/'raw'/f'pred-{n}.npz').open('xb') as file:
                np.savez(file,ids=qids,y=yr,score=s,evidence=ev,logits=zr,nearest=dr,arms=ARMS,split=sid)
        records.append(dict(classes=n,split=sid,added=len(new_ids),support_feature_s=t1-t0,
          r42_fit_s=0.,candidate_reused=True,osr_fit_s=t2-t1,calibration=(verifier.cuts.tolist() if cfg['verifier']!='gallery' else verifier.proxies.tolist()),
          osr_bytes=(out/f'verifier-{n}.npz').stat().st_size,osr_runtime_arrays=array_bytes(verifier),
          b1_median_ms=float(np.median(times[2:])),b1_p95_ms=float(np.quantile(times[2:],.95)),
          b1_scope=('shared raw+DURA+2xPAMF+verification; both R42 decisions reused' if fused else 'path+PAMF+verification; R42 decision reused'),
          query_features_s=qsecs if not start else 0.,decision_s=infer,query_count=len(qids),
          peak_cuda_mib=torch.cuda.max_memory_reserved()/2**20))
        if cfg['verifier']=='transition':
            records[-1]['opening_budget'] = verifier.audit[-1].tolist()
        if cfg['verifier']=='tails' and n==cfg['stages'][-1]:
            # Retrospective relabeling test on the fully authorized current bank.
            # Keep the initial six identities. No earlier prediction is recomputed.
            ix = np.r_[np.arange(6),np.arange(n-1,5,-1)]
            perm = None
            start_alt = 0
            t = perf_counter()
            for stop in cfg['stages']:
                perm = Model.register(verifier.x[ix[start_alt:stop]],perm,params if perm is None else None)
                start_alt = stop
            alternate = np.concatenate([perm.scores(qfeat[i:i+128])[0] for i in range(0,len(qids),128)])
            require(np.isfinite(alternate).all(),'Invalid order replay')
            with (out/'order-replay.npz').open('xb') as file:
                np.savez(file,ids=qids,score=alternate,arms=ARMS,permutation=ix)
            records[-1]['order_check'] = dict(seconds=perf_counter()-t,
                max_abs=np.max(abs(alternate-s),axis=0).tolist(),
                changed=np.sum((s>=0)!=(alternate>=0),axis=0).tolist(),count=len(qids))
        print('PREDICTED',path,n,len(y),records[-1]['peak_cuda_mib'],flush=True)
    done = dict(path=path,records=records,query_fit=False,truth_read=False,
                model_seed=cfg['seed'],arms=list(ARMS),parent=cfg['parent'],gpu=os.environ['CUDA_VISIBLE_DEVICES'])
    if fused:
        done.update(shared_state_dir='dura',shared_cost=True,verifier_paths=['raw','dura'])
        write(root/'raw/complete.json',dict(done,path='raw'))
    write(out/'complete.json',done)


if __name__=='__main__':
    run(*sys.argv[1:])
