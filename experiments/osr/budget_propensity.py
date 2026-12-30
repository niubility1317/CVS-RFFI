"""Bias of an enrolled name under a support-only, own-name-omitted null."""
from time import perf_counter
import sys
import numpy as np
from scipy.special import softmax
from experiments.pamf_phase2_practical.io import write,read,require
from experiments.pamf_phase2_practical.scalr_pilot import runtime
from . import budget_temporal as prev,budget_oob as oob,budget_replay as replay
from .budget_interface import STAGES,POSITION,panel,published,check

PRIMARY='exposure_adjusted'
ARMS=(PRIMARY,'no_shrink','mean_offset','full_offset','upper_tail','vote_compensation',
      'positive_only','named','unadjusted','static','anchor_lr')
SOURCE={'20261230-phase2-osr-budget-wisig-s2026092701-r244':'20261230-phase2-osr-budget-wisig-s2026092701-r254',
        '20261230-phase2-osr-budget-wisig-s2026092701-r246':'20261230-phase2-osr-budget-wisig-s2026092701-r255'}


def shrink(x):
    # Rows are transmitter means. The missing diagonal is excluded from every estimate.
    n=len(x)
    mu=np.nanmean(x,axis=0)
    var=np.nanvar(x,axis=0,ddof=1)/(n-1.)
    obs=np.var(mu,ddof=1)
    strength=max(0.,1.-float(np.mean(var))/max(obs,1.e-12))
    return mu,mu*strength,strength


def offsets(matrix,y):
    n=matrix.shape[1]
    require(np.isfinite(matrix).all() and np.array_equal(y,np.repeat(np.arange(n),20)),
            'Expected a balanced out-of-block table')
    mask=np.arange(n)[None]!=y[:,None]
    # No true-name column can enter the temperature or the popularity correction.
    centered=matrix-(np.where(mask,matrix,0).sum(axis=1)/(n-1.))[:,None]
    tau=max(float(np.sqrt(np.mean(centered[mask]**2)/(2.*np.log(n-1.)))),1.e-6)
    logit=np.where(mask,centered/tau,-np.inf)
    prob=softmax(logit,axis=1)*(n-1.)
    maxima=logit.max(axis=1,keepdims=True)
    ties=logit==maxima
    votes=ties/ties.sum(axis=1,keepdims=True)*(n-1.)
    def reduce(a):
        b=a.reshape(n,20,n).mean(1)
        np.fill_diagonal(b,np.nan)
        return shrink(b)
    ratio,_,strength=reduce(prob)
    # This shrinkage is toward null exposure 1, not toward zero probability.
    expected=strength*ratio+1.-strength
    location,shrunk,_=reduce(centered)
    vote,_,vstrength=reduce(votes)
    def log_bias(x):
        return tau*np.log(x.clip(1.e-12))
    exposure=log_bias(expected)
    empirical=log_bias((ratio*(n-1)+1.)/n)
    event=log_bias(vstrength*vote+1.-vstrength)
    tail=np.quantile(centered[mask].reshape(n*20,n-1),.9)
    excess=np.maximum(0.,centered-tail)
    _,peak,_=reduce(excess)
    peak-=peak.mean()
    return np.stack((exposure,empirical,shrunk,location,peak,event,
                     np.maximum(exposure,0.),np.zeros(n)),axis=1),dict(tau=tau,shrinkage=strength,
                    max_abs=float(np.max(abs(exposure))))


def calibrate(d,out,stages):
    result=[]
    old=0
    for state,row in stages:
        n=row['n']
        v,_=oob.merge(d,n,row['sid'],state.ids,old)
        z=v.sum(3)
        y=np.arange(len(v))//20
        t=perf_counter()
        penalty,info=offsets(z.mean(2)-z.std(axis=2,ddof=1)/np.sqrt(3),y)
        file=out/f'offsets-{n}.npz'
        with file.open('xb') as f:
            np.savez(f,ids=state.ids,names=state.names,offsets=penalty,sid=row['sid'])
        with np.load(file,allow_pickle=False) as f:
            require(tuple(f['ids'])==state.ids and tuple(f['names'])==state.names and
                    str(f['sid'])==row['sid'] and np.isfinite(f['offsets']).all(),'Wrong calibrated names')
            result.append(f['offsets'])
        row['detector_bytes']+=file.stat().st_size
        row.update(fit_s=perf_counter()-t,**info)
        old=n
    return result


def measure(history,models,width,p,a):
    require(tuple(width)==STAGES[:len(history)] and len(width)==len(models)==len(history)
            and np.all((p>=0)&(p<width[-1])) and np.all((a>=0)&(a<width[-1])),
            'Premature or unavailable calibration')
    z=None
    for v,b,n in zip(history,models,width,strict=True):
        require(v.shape==(len(p),n,4) and b.shape==(n,8),'Stale candidate statistics')
        current=prev.lower(v)[:,:,None]-b[None]
        if z is not None:
            current[:,:z.shape[1]]=np.minimum(current[:,:z.shape[1]],z)
        z=current
    row=np.arange(len(p))
    highest=z.max(1)
    s=np.column_stack((highest[:,:3],highest[:,3],highest[:,4:7],
                       z[row,p,0],highest[:,7],history[-1][row,p].mean(1),highest[:,0]))
    return s,z[:,:,0]


def run(path,config):
    c,rt,root=runtime(config)
    check(c)
    if path=='score':
        from .budget_score import score
        score(root,c,ARMS,PRIMARY)
        return
    require(path=='osr' and c['verifier']=='budget_propensity' and c['calibration_run']==SOURCE[panel(c)],
            'Wrong support estimator')
    d,paths=prev.frozen(root,c)
    calibration=root.parent/c['calibration_run']/'osr'
    ref=read(calibration/'complete.json')
    require(ref['run']==c['calibration_run'] and ref['base']==c['block_run']
            and ref['upstream']==panel(c) and ref['space']==POSITION,'Unmatched support replay')
    replay.device(c,rt,published(rt['project'],c,'scalr_pooled_run'))
    out=root/path
    out.mkdir()
    stages=prev.enroll(root,c,out,paths)
    offsets=calibrate(calibration,out,stages)
    print('EXPOSURE_FROZEN',len(offsets),flush=True)
    history=[]
    for stage,row,ids,terms,p,a,base,ep in prev.inputs(root,c,stages,d,paths):
        history.append(terms.sum(3)+np.tanh(.5*ep)[:,None,None])
        current=offsets[:len(history)]
        t=perf_counter()
        one=measure([x[:1] for x in history],current,stage.width,p[:1],a[:1])[0]
        mid=perf_counter()
        scores,claims=measure(history,current,stage.width,p,a)
        row.update(B1_detector_s=mid-t,detector_s=perf_counter()-mid)
        require(np.allclose(scores[:1],one) and np.isfinite(scores).all()
                and np.allclose(scores[:,ARMS.index('static')],base),'Packet or alignment error')
        with (out/f"pred-{row['n']}.npz").open('xb') as f:
            np.savez(f,names=stage.names,ids=ids,sid=row['sid'],support_ids=stage.ids,arms=ARMS,
                     pred=p,anchor=a,scores=scores,per_name=claims)
    write(out/'complete.json',dict(run=c['run_id'],space=POSITION,arms=ARMS,primary=PRIMARY,packets=len(ids),
          stages=[r for _,r in stages],upstream=panel(c),base=c['block_run']))
    print('ALL_PREDICTIONS_FROZEN',flush=True)


if __name__=='__main__':
    run(*sys.argv[1:])
