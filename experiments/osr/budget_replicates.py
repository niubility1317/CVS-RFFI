"""Variance components of same-day replicates and between-day changes on enrolled blocks."""
from time import perf_counter
import sys
import numpy as np
from experiments.pamf_phase2_practical.io import write,require
from experiments.pamf_phase2_practical.scalr_pilot import runtime
from . import budget_temporal as previous,budget_replay as replay
from .budget_interface import STAGES,POSITION,check,panel,published

PRIMARY='random_effect'
ARMS=(PRIMARY,'within','between','independent','pooled_prior','consensus_se','within_adverse',
      'robust_se','centered','residual','posterior','static','anchor_lr')


def variance(x):
    """Within-day MS / 4 and observed MS of daily means / 2, each estimating variance of the mean."""
    require(x.ndim==3 and x.shape[2]==4 and np.isfinite(x).all(),'Wrong replicate layout')
    day=x.reshape(len(x),x.shape[1],2,2)
    diff=day[:,:,:,0]-day[:,:,:,1]
    means=day.mean(3)
    return (diff**2).sum(2)/16.,np.square(means[:,:,0]-means[:,:,1])/4.


def terms(x):
    mean=x.mean(2)
    w,b=variance(x)
    # Under the exchangeable model E[b-w] is the additional between-group variance of the grand mean.
    se=np.sqrt(np.maximum(w,b))
    combined=np.sqrt((2*w+b)/3.)
    # Remove offsets shared among all names in the current packet only.
    centered=x-x.mean(1,keepdims=True)
    cw,cb=variance(centered)
    spread=np.sqrt(np.maximum(cw,cb))
    # Shrink two within and one between degrees of freedom towards the pooled replicate estimate.
    prior=np.mean(combined**2,axis=1,keepdims=True)
    shrink=np.sqrt(np.maximum((2*w+prior)/3.,(b+prior)*.5))
    # Absolute disagreement of the two shots from each date, then average over dates.
    adverse=(abs(x[:,:,0]-x[:,:,1])+abs(x[:,:,2]-x[:,:,3]))/4.
    # An unbiased estimate of the sampling standard deviation for two residual degrees of freedom.
    unbiased=2.*np.sqrt(w/np.pi)
    # Weight each date by its own empirical reliability, shrinking with both days' residuals.
    days=x.reshape(len(x),x.shape[1],2,2)
    observed=np.square(days[:,:,:,0]-days[:,:,:,1])/4.
    precision=1./(observed+2*w[:,:,None]+1.e-8)
    weights=precision/precision.sum(2,keepdims=True)
    location=np.sum(weights*days.mean(3),axis=2)
    return np.stack((mean-se,mean-np.sqrt(w),mean-np.sqrt(b),mean-combined,
                     mean-shrink,mean-np.sqrt(w+b),mean-adverse,mean-unbiased,
                     mean-spread,mean-np.sqrt(cw),location-se),axis=2)


def measure(history,p,a,width):
    require(tuple(width)==STAGES[:len(history)] and len(width)==len(history)
            and all(x.shape==(len(p),n,4) for x,n in zip(history,width,strict=True))
            and np.all((p>=0)&(p<width[-1])) and np.all((a>=0)&(a<width[-1])),
            'Unknown or future registration state')
    scores=None
    for x in history:
        active=terms(x)
        if scores is not None:
            n=scores.shape[1]
            active[:,:n]=np.minimum(active[:,:n],scores)
        scores=active
    z=scores.max(1)
    base=history[-1][np.arange(len(p)),p].mean(1)
    return np.column_stack((z,base,z[:,0])),scores[:,:,0]


def run(path,config,*,algorithm=None):
    c,rt,root=runtime(config)
    check(c)
    module=sys.modules[__name__] if algorithm is None else algorithm
    if path=='score':
        from .budget_score import score
        score(root,c,module.ARMS,module.PRIMARY)
        return
    require(path=='osr' and c['verifier']==getattr(module,'VERIFIER','budget_replicates'),'Wrong readout')
    d,paths=previous.frozen(root,c)
    replay.device(c,rt,published(rt['project'],c,'scalr_pooled_run'))
    out=root/path
    out.mkdir()
    stages=previous.enroll(root,c,out,paths)
    history=[]
    for state,row,ids,table,p,a,base,ep in previous.inputs(root,c,stages,d,paths):
        history.append(table.sum(3)+np.tanh(.5*ep)[:,None,None])
        tick=perf_counter()
        first=module.measure([x[:1] for x in history],p[:1],a[:1],state.width)[0]
        mid=perf_counter()
        scores,evidence=module.measure(history,p,a,state.width)
        row.update(B1_detector_s=mid-tick,detector_s=perf_counter()-mid)
        require(np.isfinite(scores).all() and np.allclose(scores[:1],first) and
                np.allclose(scores[:,module.ARMS.index('static')],base),'Stale or coupled decision')
        with (out/f"pred-{row['n']}.npz").open('xb') as f:
            np.savez(f,names=state.names,ids=ids,sid=row['sid'],support_ids=state.ids,
                     arms=module.ARMS,pred=p,anchor=a,scores=scores,per_name=evidence)
    write(out/'complete.json',dict(run=c['run_id'],space=POSITION,arms=module.ARMS,primary=module.PRIMARY,
          packets=len(ids),stages=[r for _,r in stages],upstream=panel(c),base=c['block_run']))
    print('ALL_PREDICTIONS_FROZEN',flush=True)


if __name__=='__main__':
    run(*sys.argv[1:])
