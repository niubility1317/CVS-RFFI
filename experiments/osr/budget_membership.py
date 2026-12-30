"""Blind RX1-20 pilot. Upstream is imported read-only from the published R148 release."""
import sys
from time import perf_counter
from pathlib import Path
import numpy as np

from experiments.pamf_phase2_practical.io import read,write,require
from experiments.pamf_phase2_practical.scalr_pilot import runtime
from .budget_interface import check,published,original,support,POSITION
from .budget_density import Detector,ARMS,PRIMARY


def take(f,ix):
    return {k:v[ix] for k,v in f.items()}


def device(c,rt,api):
    reader,bridge,rule=api.dual._freeze(c,rt)
    net=api.dual.load_pgt2(c,rt,'cuda:0',aligned_run=c['recovery_run'])
    cols=api.head_columns(read(rt['source_contract'])['classes'],rt['old_classes'])
    probe=np.random.default_rng(0).normal(size=(2,2,256)).astype('f')
    require(np.allclose(api.dual.restore(net,probe,2)[:1],api.dual.restore(net,probe[:1],1),
                        atol=.001,rtol=.001),'Restorer couples packets')
    print('PGT2_SMOKE_PASS',c['recovery_run'],flush=True)
    return (reader,bridge,net,cols),rule


def register(c,rt,root,api,dev,rule,out):
    current=None
    states=[]
    size=0
    for n,sid,names,ids,y,x in support(root.parent,c):
        if current is None:
            require(names==rt['old_classes'],'Unexpected initial identities')
        tick=perf_counter()
        f=api.dual.mapped(*dev,x,5)
        feature_s=perf_counter()-tick
        tick=perf_counter()
        current=api.SharedBudget.extend(current,c['shots'],names,f,y,ids,rule,sid)
        model=api.protected.ProtectedBudget.prepare(current)
        path=out/f'support-{n-6}.npz'
        current.save_delta(path,*f)
        size+=path.stat().st_size
        upstream_s=perf_counter()-tick
        tick=perf_counter()
        v=current.combined.support
        det=Detector.fit(current.names,current.ids,v,POSITION)
        file=out/f'osr-{n}.npz'
        det.save(file)
        det=Detector.load(file,current.names,current.ids,v,POSITION)
        stats=dict(n=n,sid=sid,count=len(current.ids),feature_s=feature_s,register_s=upstream_s,
                   detector_fit_and_reload_s=perf_counter()-tick,support_bytes=size,detector_bytes=file.stat().st_size,
                   gram_bytes=det.gram.nbytes)
        print('FROZEN',stats,flush=True)
        states.append((model,det,stats))
    return states


def classify(api,model,det,pair):
    tick=perf_counter()
    raw=model.evaluate(*pair,controls=False)
    anchor,proposal=raw['pooled'],raw['rank_paired']
    require(np.array_equal(anchor[:,:6],proposal[:,:6]) and
            np.array_equal(np.sort(anchor[:,6:],axis=1),np.sort(proposal[:,6:],axis=1)),
            'SCALR changed protected score sets')
    upstream=perf_counter()-tick
    tick=perf_counter()
    v=api.protected.views(*pair)
    scores,lr=det.score(v,proposal,space=POSITION)
    return proposal,anchor,scores,lr,upstream,perf_counter()-tick


def predict(api,model,det,stats,features,ids,dest):
    n=stats['n']
    parts=[]
    for j in range(0,len(ids),96):
        pair=tuple(take(f,slice(j,j+96)) for f in features)
        part=classify(api,model,det,pair)
        if j==0:
            one=tuple(take(f,slice(0,1)) for f in pair)
            single=classify(api,model,det,one)
            require(all(np.allclose(a[:1],b,rtol=1.e-7,atol=1.e-7)
                        for a,b in zip(part[:4],single[:4],strict=True)),'Query coupling')
            stats.update(B1_classifier_s=single[4],B1_detector_s=single[5])
        parts.append(part)
    prop,anchor,scores,lr=(np.concatenate(arr) for arr in zip(*(v[:4] for v in parts),strict=True))
    p=api._decisions(prop,det.names)[0]
    old=api._decisions(anchor,det.names)[0]
    with (dest/f'pred-{n}.npz').open('xb') as stream:
        np.savez(stream,ids=ids,names=det.names,arms=ARMS,pred=p,anchor=old,scores=scores,
                 upstream=prop,pre_rank=anchor,per_name=lr,support_ids=det.ids,sid=stats['sid'])
    stats.update(classifier_s=sum(v[4] for v in parts),detector_s=sum(v[5] for v in parts))
    print('PREDICTED',n,len(ids),stats['classifier_s'],stats['detector_s'],flush=True)


def run(path,config):
    import torch
    c,rt,root=runtime(config)
    check(c)
    require(path=='osr' and c['verifier']=='budget_membership','Wrong worker')
    api=published(rt['project'],c,'scalr_pooled_run')
    dev,rule=device(c,rt,api)
    dest=root/path
    dest.mkdir()
    with torch.inference_mode():
        states=register(c,rt,root,api,dev,rule,dest)
        bank=states[-1][1]
        d,_=original(root.parent)
        with np.load(d/'query.npz',allow_pickle=False) as f:
            require(set(f)=={'ids','iq'},'Only opaque IDs and observed IQ')
            ids,x=f['ids'],f['iq']
            require(len(set(ids))==len(ids)==len(x) and not set(ids).intersection(bank.ids)
                    and x.dtype==np.float32 and x.shape[1:]==(2,256) and np.isfinite(x).all(),
                    'Duplicate or invalid query')
        t=perf_counter()
        pair,_=api.paired_features(*dev,x,c['batch'])
        front_s=perf_counter()-t
        print('FROZEN_FEATURES',len(ids),front_s,flush=True)
        # Stateless views of target observations, never exposed to fitting or saved with truth.
        with (dest/'blind_views.npz').open('xb') as stream:
            np.savez(stream,ids=ids,space=POSITION,**{pre+'_'+k:v for pre,f in zip(('a','b'),pair)
                     for k,v in f.items() if k!='observed_iq'})
        for model,det,row in states:
            predict(api,model,det,row,pair,ids,dest)
        write(dest/'complete.json',dict(run=c['run_id'],space=POSITION,arms=ARMS,primary=PRIMARY,
              packets=len(ids),stages=[row for _,_,row in states],front_s=front_s,
              peak_mib=torch.cuda.max_memory_allocated()/2**20))
    print('ALL_PREDICTIONS_FROZEN',flush=True)


if __name__=='__main__':
    run(*sys.argv[1:])
