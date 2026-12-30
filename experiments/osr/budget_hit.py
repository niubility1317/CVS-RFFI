"""Learn the conditional correctness of an already proposed name on actual held enrollment records."""
from time import perf_counter
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit,log_expit

from experiments.pamf_phase2_practical.io import read,write,require
from experiments.pamf_phase2_practical.scalr_pilot import runtime
from . import budget_nomination as nom,budget_replay as replay,budget_oob as oob
from . import budget_temporal as timeline,budget_quotient as field,budget_differential as diff
from .budget_risk import cpu_smoke
from .budget_information import load_inputs
from .budget_interface import check,POSITION,panel,published,support,original,FIRST
from .budget_density import apply

VERSION='hit-given-registered-v1'
PRIMARY='conditional_hit'
ARMS=(PRIMARY,'utility','wrong_penalty','unconditional_ref','raw_hit','closed_only','signature_hit',
      'signature','field','anchor_lr')
HELD={True:'20261230-phase2-osr-budget-wisig-s2026092701-r283',
      False:'20261230-phase2-osr-budget-wisig-s2026092701-r284'}


def fit(x,y):
    # Preserve the actual hit/miss prevalence in the two held halves. One pseudo-observation
    # at the mean with half a success makes a perfect training fold estimable.
    mu=x.mean(0)
    sd=x.std(0).clip(1.e-5)
    v=np.clip((x-mu)/sd,-6.,6.)
    def objective(theta):
        w,a=theta[:-1],theta[-1]
        z=v@w+a
        cost=(np.logaddexp(0,z)-y*z).sum()+np.logaddexp(0.,a)-.5*a
        grad=expit(z)-y
        return cost/(len(y)+1)+.005*w@w,np.r_[v.T@grad/(len(y)+1)+.01*w,
                                                (grad.sum()+expit(a)-.5)/(len(y)+1)]
    result=minimize(objective,np.zeros(x.shape[1]+1),jac=True,method='L-BFGS-B',options={'maxiter':300})
    require(result.success and np.isfinite(result.fun),'Failure in held nomination calibration')
    return np.stack((mu,sd,result.x[:-1],np.full_like(mu,result.x[-1])))


def learn(data):
    z,p,cut=nom.descriptors(data)
    y=(p==np.arange(len(p))//20).astype(float)
    require(len(y)==20*data.shape[1],'Wrong number of held proposals')
    return (fit(z[:,:cut],y),fit(z,y),fit(z[:,cut:],y),np.array([(y.sum()+.5)/(len(y)+1)])),int(y.sum())


def policy(terms,data,p,a,prior,extra):
    base,full,closed,rate=terms
    z,_,cut=nom.descriptors(data,p)
    a_z=nom.descriptors(data[:,:,[1,0,*range(2,data.shape[2])]],a)[0]
    l0=apply(z[:,:cut],base)
    l1=apply(z,full)
    q=expit(prior)
    correction=log_expit(l1)-log_expit(l0)
    utility=q*(expit(l1)-expit(l0))
    anchor=log_expit(apply(a_z,full))-log_expit(apply(a_z[:,:cut],base))
    # P(H)/P(U) = P(K)/P(U) * P(correct caller nomination | K). Only the change in the
    # conditional log probability is added; the field score is an uncalibrated anchor.
    result=np.column_stack((prior+correction,np.tanh(prior/2)+utility,
                 np.tanh(prior/2)+2.*utility,prior+log_expit(l1)-np.log(rate[0]),
                 prior+log_expit(l1),prior+log_expit(apply(z[:,cut:],closed))-np.log(rate[0]),
                 extra+correction,extra,prior,prior+anchor))
    require(result.shape==(len(data),len(ARMS)) and np.isfinite(result).all(),'Nonfinite hit correction')
    return result,np.column_stack((expit(l0),expit(l1)))


def sources(root,c):
    require(c['held_run']==HELD[panel(c)==FIRST] and c['signature_run']==nom.REFERENCES[panel(c)==FIRST],
            'Wrong reference pair')
    src=replay.reference_state(c,root)
    d,paths=timeline.frozen(root,c)
    cal,field_path=load_inputs(root,c)
    sig=root.parent/c['signature_run']/'osr'
    held=root.parent/c['held_run']/'osr'
    for parent,tag in ((sig,diff.PRIMARY),(held,nom.PRIMARY)):
        meta=read(parent/'complete.json')
        require(meta['run']==parent.parent.name and meta['primary']==tag and meta['upstream']==panel(c)
                and meta['space']==POSITION and meta['base']==c['detector_run'],'Wrong parent policy')
    return src,d,paths,cal,field_path,sig,held


def trials(paths,state,row,iq,old):
    cal,sig,held=paths
    n,sid=row['n'],row['sid']
    physical=field.measure(iq)
    with np.load(sig/f'response-{n}.npz',allow_pickle=False) as f:
        require(str(f['sid'])==sid and str(f['version'])==diff.VERSION and
                tuple(f['names'])==state.names and tuple(f['ids'])==state.ids,'Wrong response state')
        gradient=tuple(f[f'd{k}'] for k in range(4))
    closed=[]
    ids=np.asarray(state.ids).reshape(n,20)
    for half in (0,1):
        with np.load(held/f'held-{half}-{n}.npz',allow_pickle=False) as f:
            require(str(f['sid'])==sid and str(f['version'])==nom.VERSION and tuple(f['names'])==state.names
                    and np.array_equal(ids[:,10*half:10*(half+1)].ravel(),f['train_ids'])
                    and np.array_equal(ids[:,10*(1-half):10*(2-half)].ravel(),f['probe']),
                    'Wrong nomination fold')
            closed.append((f['known'],None))
    raw,_=oob.merge(cal,n,sid,state.ids,old)
    g=field.similarity(physical,physical)
    h=diff.similarity(gradient,gradient)
    data=nom.cross(g,h,state.ids,state.ids,raw,closed,0)
    return data,physical,gradient


def calibrate(c,root,out,states,paths):
    wave=[]
    models=[]
    last=0
    for (state,row),(n,sid,_,_,_,x) in zip(states,support(root.parent,c),strict=True):
        tick=perf_counter()
        wave.append(x)
        data,physical,gradient=trials(paths,state,row,np.concatenate(wave),last)
        terms,hits=learn(data)
        file=out/f'hits-{n}.npz'
        with file.open('xb') as f:
            np.savez(f,names=state.names,ids=state.ids,sid=sid,version=VERSION,
                     **{f'coeff{i}':q for i,q in enumerate(terms)})
        with np.load(file,allow_pickle=False) as f:
            require(str(f['version'])==VERSION and str(f['sid'])==sid and tuple(f['ids'])==state.ids
                    and tuple(f['names'])==state.names,'Invalid conditional state')
            models.append((tuple(f[f'coeff{i}'] for i in range(4)),physical,gradient))
        row['detector_bytes']+=file.stat().st_size
        row.update(fit_s=perf_counter()-tick,held_correct=hits,held_count=len(data))
        print('HITS_FROZEN',n,hits,len(data),flush=True)
        last=n
    return models

def evaluate(c,root,out,states,models,controls,score_fn):
    source,d,paths,_,prior,sig,_=controls
    cap,_=original(root.parent)
    with np.load(cap/'query.npz',allow_pickle=False) as f:
        require(set(f)=={'iq','ids'},'Unexpected packet fields')
        keys,observed_iq=f['ids'],f['iq']
    v=field.measure(observed_iq)
    with np.load(sig/'blind_response.npz',allow_pickle=False) as f:
        require(np.array_equal(f['ids'],keys) and str(f['version'])==diff.VERSION,'Wrong response order')
        q=tuple(f[f'd{i}'] for i in range(4))
    for info,(terms,ref,deriv) in zip(timeline.inputs(root,c,states,d,paths),models,strict=True):
        state,row,ids,table,p,a,_,_=info
        n=row['n']
        def controlled(folder):
            with np.load(folder/f'pred-{n}.npz',allow_pickle=False) as f:
                require(np.array_equal(f['ids'],keys) and np.array_equal(ids,keys)
                        and tuple(f['support_ids'])==state.ids and tuple(f['names'])==state.names
                        and str(f['sid'])==row['sid'] and np.array_equal(f['pred'],p)
                        and np.array_equal(f['anchor'],a),'Changed proposal or input')
                if folder==source:
                    return np.stack((f['upstream'],f['pre_rank']),axis=2)
                require(f['arms'][0]==(field.PRIMARY if folder==prior else diff.PRIMARY),'Wrong control')
                return f['scores'][:,0]
        closed,old,extra=map(controlled,(source,prior,sig))
        def predict(ix):
            m=len(ids[ix])
            g=field.similarity(tuple(t[ix] for t in v),ref).reshape(m,n,20,-1)
            h=diff.similarity(tuple(t[ix] for t in q),deriv).reshape(m,n,20,-1)
            x=nom.observed(closed[ix],table[ix],g,h)
            return score_fn(terms,x,p[ix],a[ix],old[ix],extra[ix])
        tick=perf_counter()
        single=predict(slice(0,1))
        mid=perf_counter()
        batches=[predict(slice(j,j+96)) for j in range(0,len(ids),96)]
        scores,conditional=[np.concatenate(z) for z in zip(*batches,strict=True)]
        require(np.allclose(single[0],scores[:1],atol=1.e-6,rtol=1.e-6)
                and np.isfinite(conditional).all(),'Cross-packet coupling')
        row.update(B1_detector_s=mid-tick,detector_s=perf_counter()-mid)
        yield state,row,ids,p,a,scores,conditional


def run(path,config):
    c,rt,root=runtime(config)
    check(c)
    if path=='score':
        from .budget_score import score
        score(root,c,ARMS,PRIMARY)
        return
    require(path=='osr' and c['verifier']=='budget_hit' and c['cpu_only'],'Wrong conditional verification')
    controls=sources(root,c)
    _,_,paths,cal,_,sig,held=controls
    cpu_smoke(c,rt,published(rt['project'],c,'scalr_pooled_run'))
    out=root/path
    out.mkdir()
    states=timeline.enroll(root,c,out,paths)
    models=calibrate(c,root,out,states,(cal,sig,held))
    print('ALL_HIT_MODELS_FROZEN',flush=True)
    for state,row,ids,p,a,scores,conditional in evaluate(c,root,out,states,models,controls,policy):
        n=row['n']
        with (out/f'pred-{n}.npz').open('xb') as f:
            np.savez(f,names=state.names,ids=ids,support_ids=state.ids,sid=row['sid'],arms=ARMS,
                     pred=p,anchor=a,scores=scores,conditional=conditional)
        print('CONDITIONAL_DECISIONS',n,row['detector_s'],flush=True)
    write(out/'complete.json',dict(run=c['run_id'],space=POSITION,arms=ARMS,primary=PRIMARY,
          packets=len(ids),stages=[r for _,r in states],upstream=panel(c),base=c['detector_run'],
          signature=c['signature_run'],held=c['held_run']))
    print('ALL_PREDICTIONS_FROZEN',flush=True)


if __name__=='__main__':
    run(*sys.argv[1:])
