"""Paired library substitution on six partial kernels; training only on supports."""
import os
import sys
from time import perf_counter

import numpy as np
from . import aligned_plane as parent, band_span, partial_identity, named_views
from .aligned_predict import check_config
from experiments.pamf_phase2_practical.io import read, write, require

SPACE = parent.SPACE + "-swap-v1"
ARMS = ("exact_offset","linear_link","plane_margin","absolute","studentized",
        "paired","paired_coverage","paired_peak")
PRIMARY = "paired"


def design(z):
    """Each probe supplies its own scale from other *names*, never other probes."""
    require(z.ndim==3 and z.shape[1]==6 and z.shape[2]>=3 and np.isfinite(z).all(),
            'Expected six responses per registered claim')
    count=z.shape[-1]-1
    mean=(z.sum(2,keepdims=True)-z)/count
    second=((z*z).sum(2,keepdims=True)-z*z)/count
    var=np.maximum(second-mean*mean,0.)
    common=np.var(z,axis=2,keepdims=True)
    standardized=np.arcsinh((z-mean)/np.sqrt(.75*var+.25*common+1.e-6))
    return named_views.pairs(z)[1],named_views.pairs(standardized)[1]


def fit(a,b,n,paired):
    """Each row of a and b represents the same probe in two equal-size libraries."""
    if a.shape!=b.shape or a.shape!=(n*5,12) or not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("Paired enrollment evidence missing")
    shift=(a+b).mean(0)*.5
    scale=np.sqrt((a.var(0)+b.var(0))*.5+1.e-6)
    u,v=(a-shift)/scale,(b-shift)/scale
    if paired:
        cov,_=named_views.covariance(u-v,v-u,n)
    else:
        cov,_=named_views.covariance(u,v,n)
    w=np.linalg.solve(cov+1.e-4*np.eye(12),u.mean(0)-v.mean(0))
    margin=np.sqrt(.5*((u@w).var()+(v@w).var())+1.e-8)
    w=w/(scale*margin)
    return np.r_[w,-shift@w,np.quantile(a@w,.10)]


def calibrate(K):
    if K.ndim!=3 or K.shape[0]!=6 or K.shape[1]!=K.shape[2] or K.shape[1]%5 or K.shape[1]<20:
        raise ValueError("Expected complete registered five-shot kernels")
    n=K.shape[1]//5
    ix=np.arange(n*5).reshape(n,5)
    positive,negative=[],[]
    for f in range(5):
        probes=ix[:,f]
        bank=np.delete(ix,f,axis=1)
        variants=[]
        for drop in range(n):
            keep=np.delete(bank,drop,axis=0).ravel()
            z=partial_identity.responses(band_span.fit(K[:,keep][:,:,keep],4),
                                         K[:,probes][:,:,keep],K[:,probes,probes])
            # Choose the same proxy in both conditions without using probe labels.
            proxy=z[:,1].argmax(1)
            variants.append(np.stack([a[np.arange(n),proxy] for a in design(z)],axis=1))
        variants=np.stack(variants)
        # In the positive condition average alternate removals per probe to give
        # each physical record the same weight as its one negative instance.
        null=variants[np.arange(n),np.arange(n)]
        negative.append(null)
        positive.append((variants.sum(0)-null)/(n-1))
    a,b=np.concatenate(positive),np.concatenate(negative)
    return np.stack([fit(a[:,j],b[:,j],n,p) for j,p in ((0,False),(1,False),(1,True))])


def score(z,rules):
    require(rules.shape==(3,14) and np.isfinite(rules).all(),'Invalid swap rules')
    a,b=design(z)
    plain,student,pair=[x@w[:12]+w[12] for x,w in zip((a,b,b),rules,strict=True)]
    covered=b@rules[2,:12]-rules[2,13]
    return np.stack([plain,student,pair,covered,np.broadcast_to(pair.max(1,keepdims=True),pair.shape)],axis=2)


def verify_claim(feature, name, model, rules, *, space):
    """Single-record deployment with an independently loaded aligned kernel bank."""
    require(space==parent.SPACE and model.space==space and feature.shape==(parent.DEPTH,320),
            "Wrong six-kernel input")
    k=model.names.index(name)
    _,_,_,z=model.gate.full(feature[None])
    margin=float(score(z[:,:6],rules)[0,k,2])
    return dict(margin=margin,accepted=margin>=0,candidate=name,output=name if margin>=0 else None)


def run(path, config):
    import torch
    from experiments.pamf_phase2_practical.scalr_pilot import runtime, _freeze
    from experiments.pamf_phase2_practical.r42_suite_worker import _restore, head_columns
    from experiments.pamf_phase2_practical.features import load_G
    from .predict import check
    c,rt,root=runtime(config)
    check_config(c)
    require(path=='osr','Expected independent scorer')
    dst=root/path
    dst.mkdir()
    base=root.parent/c['evidence_ref']/path
    source=read(base/'complete.json')
    require(source['module']==parent.SPACE and not source['query_fit'] and not source['truth_read']
            and source['model_seed']==c['seed'] and source['parent']==c['parent']
            and [r['split'] for r in source['records']]==c['splits'],'Unmatched evidence')
    check(read(root.parent/c['aligned_run']/'open_capsule/manifest.json'),c)
    reader,bridge,_=_freeze(c,rt)
    engine=load_G(rt,'cuda:0')
    columns=head_columns(read(rt['source_contract'])['classes'],rt['old_classes'])
    def encode(x,restored):
        f,extra=parent.encode(reader,x,'cuda:0',c['batch'])
        return bridge.transform(f,restored=restored,old_columns=columns),f,extra
    def extract(a):
        return parent.extract(a,_restore(engine,a,'cuda:0',c['batch'],True),encode)

    probe=np.random.default_rng(90).normal(size=(1,2,256)).astype('f')
    require(np.isfinite(extract(probe)).all(),'Invalid frozen front end')
    print('TRANSFER_SMOKE_PASS',flush=True)
    records=[]
    states=[]
    for n,sid in zip(c['stages'],c['splits'],strict=True):
        bank_file=base/f'state-{n}.npz'
        model=parent.Membership.load(bank_file)
        require(len(model.names)==n and (not states or model.names[:len(states[-1][0])]==states[-1][0]),
                'Support prefix changed')
        start=perf_counter()
        rules=calibrate(model.gate.gram)
        duration=perf_counter()-start
        f=dst/f'state-{n}.npz'
        with f.open('xb') as out:
            np.savez(out,rules=rules,names=model.names,parent=c['evidence_ref'],space=SPACE,split=sid)
        with np.load(f,allow_pickle=False) as state:
            rules=state['rules']
        states.append((model.names,rules))
        times=[]
        for _ in range(6):
            start=perf_counter()
            decision=verify_claim(extract(probe)[0],model.names[0],model,rules,space=parent.SPACE)
            require(np.isfinite(decision['margin']),'Invalid membership smoke')
            torch.cuda.synchronize()
            times.append((perf_counter()-start)*1000.)
        records.append(dict(classes=n,split=sid,added=source['records'][len(records)]['added'],
                      support_feature_s=0.,fit_s=duration,state_bytes=f.stat().st_size+bank_file.stat().st_size,
                      incremental_state_bytes=f.stat().st_size,b1_median_ms=float(np.median(times[1:])),
                      b1_p95_ms=float(np.quantile(times[1:],.95))))
        print('SWAP_FROZEN',n,duration,flush=True)
    for (names,rules),row in zip(states,records,strict=True):
        n=row['classes']
        tic=perf_counter()
        with np.load(base/f'choices-{n}.npz',allow_pickle=False) as f:
            require(str(f['space'])==parent.SPACE and str(f['split'])==row['split']
                    and tuple(f['names'])==names and len(set(f['ids']))==len(f['ids'])==1728
                    and 'y' not in f and 'truth' not in f,'Incorrect blind table')
            z=f['predictive'][:,:6]
            scores=score(z,rules)
            require(np.allclose(scores[0],score(z[:1],rules)[0]),'Cross-record dependence')
            table=np.concatenate((f['score'][:,4,None,None]*np.ones((1,n,1)),
                                 f['claims'][:,:,[0,2]],scores),axis=2)
            with (dst/f'choices-{n}.npz').open('xb') as stream:
                np.savez(stream,ids=f['ids'],names=names,split=row['split'],arms=ARMS,space=SPACE,scores=table)
        row.update(query_count=len(z),decision_s=perf_counter()-tic)
        print('SWAP_CHOICES',n,len(z),flush=True)
    write(dst/'complete.json',dict(module=SPACE,path=path,records=records,truth_read=False,
        query_fit=False,model_seed=c['seed'],parent=c['parent'],support_and_blind_inputs=c['evidence_ref'],
        gpu=os.environ['CUDA_VISIBLE_DEVICES'],peak_cuda_mib=torch.cuda.max_memory_reserved()/2**20))


if __name__=='__main__':
    run(*sys.argv[1:])
