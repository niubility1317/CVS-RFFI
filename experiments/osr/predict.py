"""One path per worker. Only current supports and opaque independent queries enter here."""
import os
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

from experiments.pamf_phase2_practical.io import read, require, write
from experiments.pamf_phase2_practical.scalr_pilot import runtime, _freeze
from experiments.pamf_phase2_practical.r42_suite_worker import (
    orbit_features, _restore, _decisions, array_bytes, fit_r42, head_columns)
from experiments.pamf_phase2_practical.features import load_G
from .verifier import Verifier, descriptor, ARMS


def check(m,cfg):
    expected = dict(protocol_schema='p2_min_v1',phase2_data_status='VALIDATED_ONCE',
                    capsule_id=cfg['capsule'],split_ids=cfg['splits'],receiver=cfg['receiver'],
                    k=cfg['shots'],single_leo_observation=True,clean_source_runtime_access=False,
                    query_fit_access=False,query_decision_policy='per_sample_all_registered_classes')
    if cfg.get('paired_clean'):
        expected.update(single_leo_observation=False,input_view='paired_clean')
    if 'aligned_run' in cfg or cfg.get('verifier')=='aligned_fields':
        from .aligned_predict import check_config
        check_config(cfg)
        expected.update(alignment=dict(version='wisig-24-same-prefix-v2',common_delay=24,
                                       upstream_removed=0,window=[24,280],fs_hz=25000000))
    require(m==expected, 'Wrong OSR data handle or extra metadata')


def take(batch,cfg,sid,start,n,prior):
    require(set(batch)=={'ids','iq','y','names','split_id','capsule_id'}
            and str(batch['split_id'])==sid and str(batch['capsule_id'])==cfg['capsule'],
            'Unexpected support role or split')
    ids = batch['ids'].tolist()
    labels = np.repeat(np.arange(start,n),cfg['shots'])
    require(len(ids)==len(labels) and len(set(ids))==len(ids) and not set(ids)&set(prior)
            and np.array_equal(batch['y'],labels) and len(batch['names'])==n-start
            and batch['iq'].shape==(len(ids),2,256), 'Support physical IDs or labels differ')
    return ids, batch['names'].tolist(), batch['iq']


def run(path):
    import torch
    cfg,rt,root = runtime('configs/osr_r01.json')
    require(path in cfg['paths'], 'Unknown input path')
    out = root/path
    out.mkdir()
    print('WORKER',os.getpid(),os.getcwd(),os.environ['CUDA_VISIBLE_DEVICES'],path,flush=True)
    reader,bridge,rule = _freeze(cfg,rt)
    engine = load_G(rt,'cuda:0') if path=='dura' else None
    columns = head_columns(read(rt['source_contract'])['classes'],rt['old_classes'])
    def extract(iq):
        if engine is not None:
            iq = _restore(engine,iq,'cuda:0',cfg['batch'],True)
        f,_ = orbit_features(reader,iq,'cuda:0',cfg['batch'],True)
        return bridge.transform(f,restored=engine is not None,old_columns=columns)

    probe = np.random.default_rng(90).normal(size=(2,2,256)).astype('f')
    require(np.isfinite(descriptor(extract(probe))).all(), 'Path smoke failed')
    print('PATH_SMOKE_PASS',path,flush=True)
    cap = root/'capsule'
    check(read(cap/'manifest.json'),cfg)
    ids,names,all_features,records = [],[],{},[]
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
        all_features = {k:np.concatenate([all_features[k],v]) if start else v for k,v in f.items()}
        base = fit_r42(all_features,np.repeat(np.arange(n),cfg['shots']),ids,fixed=rule)
        t2 = perf_counter()
        verifier = Verifier.register(descriptor(f).reshape(n-start,cfg['shots'],-1),verifier)
        t3 = perf_counter()
        verifier.save(out/f'verifier-{n}.npz')
        np.savez(out/f'r42-support-{n}.npz',**all_features,ids=ids,names=names)
        verifier = Verifier.load(out/f'verifier-{n}.npz')
        def decide(features):
            logits,dist = base.evaluate(features)
            y,_ = _decisions(logits,names)
            score,ev = verifier.scores(descriptor(features),y)
            return y,score,ev,logits,dist
        timings = []
        for _ in range(12):
            t = perf_counter()
            decide(extract(probe[:1]))
            torch.cuda.synchronize()
            timings.append(1000*(perf_counter()-t))
        print('FROZEN',n,round(t3-t0,3),flush=True)
        # The per-sample feature cache is read only for inference after each fit.
        if qids is None:
            with np.load(cap/'query.npz',allow_pickle=False) as q:
                require(set(q)=={'ids','iq'}, 'Unexpected query field')
                qids = q['ids']
                require(len(set(qids))==len(qids)==len(q['iq']), 'Repeated query ID')
                tic = perf_counter()
                qfeat = extract(q['iq'])
                qsecs = perf_counter()-tic
        require(not set(qids)&set(ids), 'Support and query overlap')
        tic = perf_counter()
        y,s,ev,z,d = decide(qfeat)
        infer = perf_counter()-tic
        require(s.shape==(len(qids),len(ARMS)) and np.isfinite(s).all(), 'Missing prediction')
        with (out/f'pred-{n}.npz').open('xb') as file:
            np.savez(file,ids=qids,y=y,score=s,evidence=ev,logits=z,nearest=d,arms=ARMS,split=sid)
        records.append(dict(classes=n,split=sid,added=len(new_ids),support_feature_s=t1-t0,
          r42_fit_s=t2-t1,osr_fit_s=t3-t2,r42_arrays=array_bytes(base),
          osr_bytes=(out/f'verifier-{n}.npz').stat().st_size,osr_runtime_arrays=array_bytes(vars(verifier.geometry))+verifier.thresholds.nbytes,
          b1_median_ms=float(np.median(timings[2:])),b1_p95_ms=float(np.quantile(timings[2:],.95)),
          query_features_s=qsecs if not start else 0.,decision_s=infer,query_count=len(qids),
          peak_cuda_mib=torch.cuda.max_memory_reserved()/2**20))
        print('PREDICTED',path,n,len(y),records[-1]['peak_cuda_mib'],flush=True)
    write(out/'complete.json',dict(path=path,records=records,query_fit=False,truth_read=False,
          model_seed=cfg['seed'],arms=list(ARMS),parent=cfg['parent'],gpu=os.environ['CUDA_VISIBLE_DEVICES']))


if __name__=='__main__':
    run(sys.argv[1])
