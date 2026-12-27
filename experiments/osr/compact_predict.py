"""WiSig prediction with frozen PAMF/DURA and optional 4288 aggregate coefficients."""
import os
import sys
from time import perf_counter

import numpy as np
import torch

from experiments.pamf_phase2_practical.io import activate, read, require, write
from experiments.pamf_phase2_practical.scalr_pilot import runtime
from experiments.pamf_phase2_practical.trisig_source import load
from experiments.pamf_phase2_practical.features import load_G
from experiments.pamf_phase2_practical.r42_suite_worker import orbit_features, _restore
from .compact_bank import Bank, SPACE, WIDTH, register, pack
from .predict import check, take

ARMS=('quartet','peak_event','combined','combined_event',
      'target_ball','target_cap','aggregate_ball','aggregate_cap')
PRIMARY='aggregate_cap'


def run(path,config):
    cfg,rt,root=runtime(config)
    require(path=='osr' and cfg['verifier']=='compact_bank','Unexpected task')
    activate(rt)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    reader=load(rt,cfg['seed'],'cuda:0')['reader']
    engine=load_G(rt,'cuda:0')
    with np.load(root/'aggregate.npz',allow_pickle=False) as f:
        require(set(f.files)=={'origin','space','seed'} and str(f['space'])==SPACE
                and int(f['seed'])==cfg['seed'] and f['origin'].shape==(WIDTH,),'Wrong summary')
        origin=f['origin']
    def mapping(iq):
        restored=_restore(engine,iq,'cuda:0',cfg['batch'],True)
        return pack(*(orbit_features(reader,view,'cuda:0',cfg['batch'],True)[0]
                      for view in (iq,restored)))

    out=root/path
    out.mkdir()
    probe=np.random.default_rng(90).normal(size=(2,2,256)).astype('f')
    smoke=mapping(probe)
    require(smoke.shape==(2,WIDTH) and np.isfinite(smoke).all(),'Failed checkpoint check')
    print('NO_QUERY_SMOKE_PASS',cfg['seed'],flush=True)
    cap=root.parent/cfg['reference_run']/'capsule'
    check(read(cap/'manifest.json'),cfg)
    models=[None,None]
    qids=None
    ids,names,records=[],[],[]
    for n,sid in zip(cfg['stages'],cfg['splits'],strict=True):
        with np.load(cap/(sid+'.npz'),allow_pickle=False) as f:
            added,tx,iq=take(f,cfg,sid,len(names),n,ids)
        ids.extend(added)
        names.extend(tx)
        require(names[:6]==rt['old_classes'] and len(set(names))==n,'Wrong registration prefix')
        t0=perf_counter()
        current=mapping(iq).reshape(len(tx),5,WIDTH)
        t1=perf_counter()
        fits=[]
        for j,mode in enumerate(('target','aggregate')):
            tick=perf_counter()
            model=register(tx,current,space=SPACE,previous=models[j],
                           origin=origin if j and models[j] is None else None)
            fits.append(perf_counter()-tick)
            filename=out/f'{mode}-{n}.npz'
            model.save(filename)
            models[j]=Bank.load(filename)
            require(models[j].names==tuple(names) and models[j].mode==mode,'Reload mismatch')
        del current,iq
        times=[]
        for _ in range(12):
            tick=perf_counter()
            models[1].verify_one(mapping(probe[:1])[0],space=SPACE)
            torch.cuda.synchronize()
            times.append(1000*(perf_counter()-tick))
        print('FROZEN',path,n,round(fits[1],4),flush=True)
        seconds=0.
        if qids is None:
            with np.load(cap/'query.npz',allow_pickle=False) as f:
                require(set(f.files)=={'ids','iq'},'Invalid query fields')
                qids=f['ids']
                require(len(set(qids))==len(qids)==len(f['iq'])==1728,'Wrong query set')
                tick=perf_counter()
                qfeat=mapping(f['iq'])
                seconds=perf_counter()-tick
        require(not set(ids)&set(qids),'Support and query overlap')
        tick=perf_counter()
        answers=[model.scores(qfeat) for model in models]
        elapsed=perf_counter()-tick
        s,h=[np.column_stack(items) for items in zip(*answers)]
        require(s.shape==(len(qids),4) and h.shape==(len(qids),2*n)
                and np.isfinite(s).all() and np.isfinite(h).all(),'Broken bank prediction')
        with (out/f'native-{n}.npz').open('xb') as f:
            np.savez(f,ids=qids,split=sid,names=names,score=s,evidence=h,arms=ARMS[4:],space=SPACE)
        records.append(dict(classes=n,split=sid,added=len(added),support_feature_s=t1-t0,
            evidence_reused=False,fit_s=fits[1],target_fit_s=fits[0],
            state_bytes=(out/f'aggregate-{n}.npz').stat().st_size,
            b1_median_ms=float(np.median(times[2:])),b1_p95_ms=float(np.quantile(times[2:],.95)),
            query_features_s=seconds,decision_s=elapsed,query_count=len(qids),
            peak_cuda_mib=torch.cuda.max_memory_reserved()/2**20))
        print('PREDICTED',path,n,len(qids),records[-1]['peak_cuda_mib'],flush=True)
    write(out/'complete.json',dict(path=path,records=records,query_fit=False,truth_read=False,
          model_seed=cfg['seed'],parent=cfg['parent'],gpu=os.environ['CUDA_VISIBLE_DEVICES'],
          module=SPACE,summary_bytes=origin.nbytes,origin_shape=list(origin.shape),
          input_roles=['frozen_PAMF','frozen_DURA','contract_metadata','mean_raw_restored',
                       'current_enrollment','blind_received_probe']))


def append_controls(root,cfg):
    """Only at scoring time, after every stage is frozen, add historical paired controls."""
    meta=read(root/'osr/complete.json')
    require(meta['module']==SPACE and not meta['query_fit'] and not meta['truth_read']
            and [t['split'] for t in meta['records']]==cfg['splits'],'Unfinished compact predictions')
    for n,sid in zip(cfg['stages'],cfg['splits'],strict=True):
        with np.load(root/'osr'/f'native-{n}.npz',allow_pickle=False) as a, np.load(
                root.parent/cfg['relative_ref']/'osr'/f'pred-{n}.npz',allow_pickle=False) as b:
            require(str(a['split'])==str(b['split'])==sid and np.array_equal(a['ids'],b['ids'])
                    and np.array_equal(a['names'],b['names']) and tuple(a['arms'])==ARMS[4:]
                    and tuple(b['arms'][[0,1,6,7]])==ARMS[:4],'Different comparison trial')
            control=b['evidence'].reshape(len(a['ids']),4,n)[:,[0,3]].reshape(len(a['ids']),2*n)
            with (root/'osr'/f'pred-{n}.npz').open('xb') as stream:
                np.savez(stream,ids=a['ids'],names=a['names'],split=sid,space=SPACE,arms=ARMS,
                         score=np.column_stack((b['score'][:,[0,1,6,7]],a['score'])),
                         evidence=np.column_stack((control,a['evidence'])))


if __name__=='__main__':
    run(*sys.argv[1:])
