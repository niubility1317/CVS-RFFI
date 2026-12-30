"""Use held-out transmitter reliability to shrink the effect of a proposed identity."""
from time import perf_counter
import sys

import numpy as np
from scipy.special import expit,log_expit

from experiments.pamf_phase2_practical.io import write,require
from experiments.pamf_phase2_practical.scalr_pilot import runtime
from . import budget_temporal as timeline,budget_hit as hit,budget_nomination as nom
from .budget_risk import cpu_smoke
from .budget_interface import check,POSITION,panel,published,support
from .budget_density import apply

VERSION='held-device-reliability-v1'
PRIMARY='held_utility'
ARMS=(PRIMARY,'full_utility','pooled_utility','wrong_penalty','conditional_ratio','no_signature',
      'direct_hit','signature','field','anchor_lr')


def worst_risk(a,b):
    """Minimize max_j a_j*t^2 - 2*b_j*t for the two held directions, on [0,1]."""
    a,b=np.asarray(a),np.asarray(b)
    require(a.shape==b.shape==(2,) and (a>=0).all() and np.isfinite(a+b).all(),'Two non-negative curvatures')
    candidates=[0.,1.]
    for x,y in zip(a,b,strict=True):
        if x>0:
            candidates.append(float(np.clip(y/x,0.,1.)))
    if a[0]!=a[1]:
        candidates.append(float(np.clip(2.*(b[0]-b[1])/(a[0]-a[1]),0.,1.)))
    return min(candidates,key=lambda t:(float(np.max(a*t*t-2*b*t)),t))


def reliability(data):
    n=data.shape[1]
    z,p,cut=nom.descriptors(data)
    y=(p==np.arange(len(p))//20).astype(float)
    prob=np.empty((len(y),2))
    # The base nominations were made on disjoint K10 supports. Here only the two
    # error calibrators exclude the entire held transmitter, not its enrollment.
    for tx in range(n):
        test=np.arange(len(y))//20==tx
        for k,x in enumerate((z[:,:cut],z)):
            w=hit.fit(x[~test],y[~test])
            prob[test,k]=expit(apply(x[test],w))
    d=prob[:,1]-prob[:,0]
    delta=y-prob[:,0]
    def halves(x):
        return x.reshape(n,2,10).mean((0,2))
    a,b=halves(d*d),halves(d*delta)
    shrink=worst_risk(a,b)
    common=np.clip(b.sum()/a.sum(),0.,1.) if a.sum()>0 else 0.
    ls0=halves(delta*delta)
    ls1=halves((delta-d)**2)
    robust=halves((delta-shrink*d)**2)
    require(np.all(robust<=ls0+1.e-10),'Not minimizing held Brier excess')
    return np.array([shrink,common]),dict(fraction=shrink,pooled_fraction=float(common),
         brier_base=ls0.tolist(),brier_full=ls1.tolist(),brier_shrunk=robust.tolist())


def adjustment(raw,h0,h1,alpha):
    # Estimated advantage due to the *additional* evidence about correct naming.
    return np.tanh(.5*raw)+expit(raw)*alpha*(h1-h0)


def policy(terms,data,p,a,raw,sig):
    base,full,weights=terms
    z,_,cut=nom.descriptors(data,p)
    alt,_,_=nom.descriptors(data[:,:,[1,0,*range(2,data.shape[2])]],a)
    def estimate(x):
        u=apply(x[:,:cut],base)
        v=apply(x,full)
        return expit(u),expit(v),log_expit(v)-log_expit(u)
    q0,q1,delta=estimate(z)
    a0,a1,_=estimate(alt)
    t,r=weights
    h=(1.-t)*q0+t*q1
    main=adjustment(sig,q0,q1,t)
    out=np.column_stack((main,adjustment(sig,q0,q1,1.),adjustment(sig,q0,q1,r),
           adjustment(sig,q0,q1,2.*t),sig+np.log(h.clip(1.e-15))-np.log(q0.clip(1.e-15)),
           adjustment(raw,q0,q1,t),raw+delta,sig,raw,adjustment(sig,a0,a1,t)))
    require(out.shape==(len(data),len(ARMS)) and np.isfinite(out).all(),'Invalid risk correction')
    return out,np.column_stack((q0,q1,h))


def calibrate(c,root,out,states,paths):
    wave=[]
    models=[]
    last=0
    for (state,row),(n,sid,_,_,_,x) in zip(states,support(root.parent,c),strict=True):
        tick=perf_counter()
        wave.append(x)
        data,physical,gradient=hit.trials(paths,state,row,np.concatenate(wave),last)
        params,hits=hit.learn(data)
        weights,stats=reliability(data)
        file=out/f'reliability-{n}.npz'
        with file.open('xb') as f:
            np.savez(f,names=state.names,ids=state.ids,sid=sid,version=VERSION,
                     base=params[0],full=params[1],weights=weights)
        with np.load(file,allow_pickle=False) as f:
            require(str(f['version'])==VERSION and str(f['sid'])==sid and tuple(f['ids'])==state.ids
                    and tuple(f['names'])==state.names,'Wrong risk state')
            models.append(((f['base'],f['full'],f['weights']),physical,gradient))
        row['detector_bytes']+=file.stat().st_size
        row.update(fit_s=perf_counter()-tick,held_correct=hits,held_count=len(data),**stats)
        print('RELIABILITY_FROZEN',n,weights,flush=True)
        last=n
    return models


def run(path,config):
    c,rt,root=runtime(config)
    check(c)
    if path=='score':
        from .budget_score import score
        score(root,c,ARMS,PRIMARY)
        return
    require(path=='osr' and c['verifier']=='budget_shrink' and c['cpu_only'],'Wrong held utility method')
    controls=hit.sources(root,c)
    _,_,paths,cal,_,sig,held=controls
    cpu_smoke(c,rt,published(rt['project'],c,'scalr_pooled_run'))
    out=root/path
    out.mkdir()
    states=timeline.enroll(root,c,out,paths)
    models=calibrate(c,root,out,states,(cal,sig,held))
    print('ALL_RELIABILITY_FROZEN',flush=True)
    for state,row,ids,p,a,scores,conditional in hit.evaluate(c,root,out,states,models,controls,policy):
        n=row['n']
        with (out/f'pred-{n}.npz').open('xb') as f:
            np.savez(f,names=state.names,ids=ids,support_ids=state.ids,sid=row['sid'],arms=ARMS,
                     pred=p,anchor=a,scores=scores,conditional=conditional)
        print('RELIABILITY_DECISIONS',n,row['detector_s'],flush=True)
    write(out/'complete.json',dict(run=c['run_id'],space=POSITION,arms=ARMS,primary=PRIMARY,
          packets=len(ids),stages=[r for _,r in states],upstream=panel(c),base=c['detector_run'],
          signature=c['signature_run'],held=c['held_run']))
    print('ALL_PREDICTIONS_FROZEN',flush=True)


if __name__=='__main__':
    run(*sys.argv[1:])
