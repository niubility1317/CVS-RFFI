"""R20 open-set deployment on the original held-receiver capsule."""
import os
import sys
from time import perf_counter
import numpy as np
from experiments.pamf_phase2_practical.io import read,require,write
from experiments.pamf_phase2_practical.scalr_pilot import runtime,_freeze
from experiments.pamf_phase2_practical.r42_suite_worker import orbit_features,_restore,_decisions,head_columns,subset
from experiments.pamf_phase2_practical.features import load_G
from .predict import check,take
from .r20_gate import r20,Gate,ARMS


def paired_margin(file,ids,sid):
    with np.load(file,allow_pickle=False) as f:
        require(str(f['split'])==sid and np.array_equal(f['ids'],ids),'Wrong gate reference')
        return f['score'][:,f['arms'].tolist().index('joint_guard')]


def run(path,config):
    import torch
    cfg,rt,root = runtime(config)
    require(cfg['verifier']=='r20' and path in cfg['paths'],'Unexpected R20 task')
    prior = root.parent/cfg['reference_run']
    ref = root.parent/cfg['gate_run']/path
    out = root/path
    out.mkdir()
    print('WORKER',os.getpid(),os.getcwd(),os.environ['CUDA_VISIBLE_DEVICES'],path,flush=True)
    reader,bridge,fixed = _freeze(cfg,rt)
    engine = load_G(rt,'cuda:0') if path=='dura' else None
    columns = head_columns(read(rt['source_contract'])['classes'],rt['old_classes'])
    route = 'S1Q1' if engine is not None else 'S0Q0'
    def mapping(iq,batch):
        if engine is not None:
            iq = _restore(engine,iq,'cuda:0',batch,True)
        f,_ = orbit_features(reader,iq,'cuda:0',batch,True)
        return bridge.transform(f,restored=engine is not None,old_columns=columns)
    probe = np.random.default_rng(90).normal(size=(2,2,256)).astype('f')
    require(np.isfinite(mapping(probe,2)['teacher_probs']).all(),'R20 path smoke failed')
    print('PATH_SMOKE_PASS',path,flush=True)
    cap = prior/'capsule'
    check(read(cap/'manifest.json'),cfg)
    done = read(ref/'complete.json')
    require(done['path']==path and done['parent']==cfg['parent'] and done['model_seed']==cfg['seed']
            and not done['query_fit'] and not done['truth_read'],'Wrong frozen OSR control')
    ids,names,records,chain = [],[],[],[]
    qids = None
    for n,sid in zip(cfg['stages'],cfg['splits'],strict=True):
        with np.load(cap/(sid+'.npz'),allow_pickle=False) as batch:
            added,tx,iq = take(batch,cfg,sid,len(names),n,ids)
            y = batch['y']
        ids.extend(added)
        names.extend(tx)
        require(names[:6]==rt['old_classes'] and len(set(names))==n,'Unexpected class order')
        t0 = perf_counter()
        f = mapping(iq,cfg['shots'])
        t1 = perf_counter()
        current = r20.Step.register(names,f,y,added,route,cfg['run_id']+'/'+route+'/'+sid,fixed,chain)
        t2 = perf_counter()
        gate = Gate.register(current)
        t3 = perf_counter()
        current.save(out/f'local-{n}.npz')
        gate.save(out/f'verifier-{n}.npz')
        chain.append(r20.Step.load(out/f'local-{n}.npz',chain))
        gate = Gate.load(out/f'verifier-{n}.npz')
        timings = []
        for _ in range(12):
            t = perf_counter()
            one = mapping(probe[:1],1)
            result = gate.verify_one(chain,one,0.)
            torch.cuda.synchronize()
            timings.append(1000*(perf_counter()-t))
        official = r20.predict_one(chain,one)
        require(np.allclose(official['raw_scores'],result['raw_scores'])
                and official['scores'].argmax()==result['candidate'],'R20 single candidate mismatch')
        print('FROZEN',path,n,round(t3-t0,3),flush=True)
        if qids is None:
            with np.load(cap/'query.npz',allow_pickle=False) as q:
                require(set(q)=={'ids','iq'},'Unexpected query field')
                qids = q['ids']
                require(len(set(qids))==len(qids)==len(q['iq']),'Repeated query ID')
                t = perf_counter()
                qfeat = mapping(q['iq'],cfg['batch'])
                seconds = perf_counter()-t
        require(not set(qids)&set(ids),'Support query overlap')
        base = paired_margin(ref/f'pred-{n}.npz',qids,sid)
        t = perf_counter()
        parts = [gate.evaluate(chain,subset(qfeat,slice(i,i+128)),base[i:i+128]) for i in range(0,len(qids),128)]
        logits,scores,raw,distance,ev = [np.concatenate(p) for p in zip(*parts)]
        pred,_ = _decisions(logits,names)
        elapsed = perf_counter()-t
        require(np.isfinite(scores).all() and np.array_equal(scores[:,0],base),'Gate parity or finite error')
        with (out/f'pred-{n}.npz').open('xb') as file:
            np.savez(file,ids=qids,y=pred,score=scores,raw_scores=raw,evidence=ev,logits=logits,
                     nearest=distance,arms=ARMS,split=sid)
        records.append(dict(classes=n,split=sid,added=len(added),support_feature_s=t1-t0,
             r42_fit_s=0.,r20_fit_s=t2-t1,osr_fit_s=t3-t2,osr_bytes=(out/f'verifier-{n}.npz').stat().st_size,
             cumulative_R20_bytes=sum(p.stat().st_size for p in out.glob('local-*.npz')),
             b1_median_ms=float(np.median(timings[2:])),b1_p95_ms=float(np.quantile(timings[2:],.95)),
             b1_scope='G if applicable, PAMF, R20 and new gate. Excludes cached R06 decision.',
             query_features_s=seconds if not records else 0.,decision_s=elapsed,query_count=len(qids),
             peak_cuda_mib=torch.cuda.max_memory_reserved()/2**20))
        print('PREDICTED',path,n,len(pred),flush=True)
    write(out/'complete.json',dict(path=path,records=records,query_fit=False,truth_read=False,
          model_seed=cfg['seed'],arms=list(ARMS),parent=cfg['parent'],gpu=os.environ['CUDA_VISIBLE_DEVICES']))


if __name__=='__main__':
    run(*sys.argv[1:])
