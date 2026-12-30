"""A single proper loss for all enrolled names and one unregistered state.

The external nomination is fixed. The four possible omitted enrollment blocks
induce an interval of decision advantages, not four independent test packets.
"""
from dataclasses import dataclass
from time import perf_counter
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp,softmax

from experiments.pamf_phase2_practical.io import read,write,require
from experiments.pamf_phase2_practical.scalr_pilot import runtime
from . import budget_replay as replay,budget_episode as episode,budget_quotient as field
from .budget_risk import cpu_smoke
from .budget_interface import panel,check,published,support,POSITION
from .budget_information import DETECTORS

PRIMARY='protected_decision'
ARMS=(PRIMARY,'mean_decision','protected_member','protected_penalty','standalone','member',
      'most_likely_name','strict_name','one_gallery','field','anchor_lr')
VERSION='proper-list-omission-v1'
BLOCKS=np.arange(20)//5


def pairs(q,w,x,f):
    return np.concatenate((episode.evidence(q,x),field.similarity(w,f)),axis=-1)


def pool(x):
    """All per-name values precede any operation that uses other names."""
    require(x.shape[2:]==(15,16),'Expected three disjoint enrollment blocks')
    avg=x.mean(2)
    peak=np.partition(x,-3,axis=2)[:,:,-3:].mean(2)
    spread=x.std(2)
    votes=x.reshape(len(x),x.shape[1],3,5,-1).mean(3)
    return np.concatenate((avg,peak,spread,votes.min(2)),axis=2)


def contrasts(x):
    # Each background consists solely of the probe's current enrolled competitors.
    z=(x-x.mean(1,keepdims=True))/np.sqrt(x.var(1,keepdims=True)+1.e-8)
    highest=z.max(1,keepdims=True)
    second=np.partition(z,-2,axis=1)[:,-2:-1]
    gap=z-np.where(z==highest,second,highest)
    common=np.broadcast_to(highest,x.shape)
    return np.concatenate((x,z,gap,common),axis=2)


def training(gram,n):
    require(gram.shape==(20*n,20*n,16) and n>=3 and np.isfinite(gram).all(),'Unmatched support')
    features=[]
    targets=[]
    for b in range(4):
        held=np.tile(BLOCKS==b,n)
        y=np.flatnonzero(held)//20
        g=pool(gram[held][:,~held].reshape(-1,n,15,16))
        # Two counterfactuals of identical size. No self record or omitted class
        # enters the remaining comparisons or their relative normalisation.
        other=(y+1+(np.arange(len(y))+5*b)%(n-1))%n
        features.extend([contrasts(episode.omit(g,other)),contrasts(episode.omit(g,y))])
        targets.extend([y-(other<y),np.full(len(y),n-1)])
    return np.concatenate(features),np.concatenate(targets)


def logits(x,theta):
    # Total known and unknown prior masses are equal. Each enrolled name has mass 1/N
    # relative to the unknown state. This is independent of the query composition.
    v=(x@theta[:-1])+theta[-1]-np.log(x.shape[1])
    return np.column_stack((v,np.zeros(len(v))))


def fit(x,y):
    mu=x.mean((0,1))
    sd=x.std((0,1)).clip(1.e-6)
    z=np.clip((x-mu)/sd,-5.,5.)
    rows=np.arange(len(y))
    require(len(y)==len(x) and np.sum(y==x.shape[1])*2==len(y),'Unbalanced calibration')
    def objective(w):
        score=logits(z,w)
        value=logsumexp(score,axis=1)-score[rows,y]
        delta=softmax(score,axis=1)
        delta[rows,y]-=1.
        d=delta[:,:-1]
        gradient=np.einsum('ki,kid->d',d,z)/len(x)+.01*w[:-1]
        return value.mean()+.005*w[:-1]@w[:-1],np.r_[gradient,d.sum()/len(x)]
    result=minimize(objective,np.zeros(x.shape[2]+1),method='L-BFGS-B',jac=True,options={'maxiter':350})
    require(result.success and np.isfinite(result.x).all(),'Joint log score fit failed: '+result.message)
    return mu,sd,result.x,float(result.fun)


def interval(x):
    """Conservative signed correction nearest zero in the four-block interval."""
    return np.maximum(x.min(1),0.)+np.minimum(x.max(1),0.)


def action(prob,p,a,margin):
    count,g,n1=prob.shape
    require(g==4 and count==len(p)==len(a)==len(margin)
            and np.all((p>=0)&(p<n1-1)) and np.all((a>=0)&(a<n1-1))
            and np.all(prob>=0) and np.allclose(prob.sum(2),1.),'Unmatched decision states')
    unknown=prob[:,:,-1]
    i=np.arange(count)
    right=prob[i,:,p]
    wrong=1.-right-unknown
    anchor=prob[i,:,a]
    raw=right-unknown
    old=np.tanh(.5*margin)
    values=np.column_stack((old+interval(raw),old+raw.mean(1),
            old+interval(1.-2*unknown),old+interval(raw-wrong),raw.mean(1),
            (1.-2*unknown).mean(1),(prob[:,:,:-1].max(2)-unknown).mean(1),
            (raw-wrong).mean(1),old+raw[:,0],margin,old+interval(anchor-unknown)))
    states=np.column_stack((right.mean(1),wrong.mean(1),unknown.mean(1)))
    require(values.shape==(count,len(ARMS)) and np.isfinite(values).all(),'Invalid actions')
    return values,states


@dataclass(frozen=True)
class Detector:
    names: tuple
    ids: tuple
    raw: tuple
    fields: tuple
    mean: np.ndarray
    scale: np.ndarray
    weights: np.ndarray

    @classmethod
    def load(cls,path,names,ids,raw,fields):
        with np.load(path,allow_pickle=False) as f:
            require(str(f['version'])==VERSION and tuple(f['names'])==tuple(names)
                    and tuple(f['ids'])==tuple(ids) and len(ids)==len(raw[0])==len(fields[0])==20*len(names),
                    'Wrong registration version')
            return cls(tuple(names),tuple(ids),raw,fields,f['mean'],f['scale'],f['weights'])

    def posterior(self,v,h):
        x=pairs(v,h,self.raw,self.fields).reshape(len(v[0]),len(self.names),20,16)
        parts=[]
        for b in range(4):
            f=contrasts(pool(x[:,:,BLOCKS!=b]))
            t=np.clip((f-self.mean)/self.scale,-5.,5.)
            parts.append(softmax(logits(t,self.weights),axis=1))
        return np.stack(parts,axis=1)


def register(root,c,src,views,out):
    roster=[]
    enrolled=[]
    bank=None
    received=[]
    models=[]
    rows=[]
    for n,sid,names,ids,_,x in support(root.parent,c):
        t=perf_counter()
        roster.extend(names)
        enrolled.extend(ids.tolist())
        with np.load(src/f'support-{n-6}.npz',allow_pickle=False) as f:
            require(str(f['sid'])==sid and np.array_equal(f['ids'],ids) and f['names'].tolist()==roster
                    and np.array_equal(f['a_observed_iq'],x),'Wrong matched support')
            a,b=({k[2:]:f[k] for k in f if k.startswith(pre)} for pre in ('a_','b_'))
            b['observed_iq']=a['observed_iq']
        delta=views(a,b)
        bank=delta if bank is None else tuple(np.concatenate(pair) for pair in zip(bank,delta,strict=True))
        received.append(x)
        h=field.measure(np.concatenate(received))
        train,target=training(pairs(bank,h,bank,h),n)
        mu,sd,w,loss=fit(train,target)
        path=out/f'osr-{n}.npz'
        with path.open('xb') as f:
            np.savez(f,version=VERSION,names=roster,ids=enrolled,sid=sid,mean=mu,scale=sd,weights=w)
        models.append(Detector.load(path,roster,enrolled,bank,h))
        rows.append(dict(n=n,sid=sid,count=len(enrolled),detector_bytes=path.stat().st_size,
                         detector_fit_s=perf_counter()-t,fit_objective=loss,calibration_pairs=len(target)//2))
        print('PROPER_LOSS_FROZEN',n,rows[-1]['detector_fit_s'],loss,flush=True)
    return models,rows

def run(path,config):
    c,rt,root=runtime(config)
    check(c)
    if path=='score':
        from .budget_score import score
        score(root,c,ARMS,PRIMARY)
        return
    require(path=='osr' and c['verifier']=='budget_simplex' and c['cpu_only'] and
            c['detector_run']==DETECTORS[panel(c)],'Incompatible posterior family')
    src=replay.reference_state(c,root)
    prior=root.parent/c['detector_run']/'osr'
    meta=read(prior/'complete.json')
    require(meta['upstream']==panel(c) and meta['primary']==field.PRIMARY
            and meta['base']==c['block_run'] and meta['space']==POSITION,'Wrong field control')
    api=published(rt['project'],c,'scalr_pooled_run')
    cpu_smoke(c,rt,api)
    views=api.protected.views
    out=root/path
    out.mkdir()
    states,rows=register(root,c,src,views,out)
    print('ALL_POLICIES_FROZEN',flush=True)
    ids,obs=replay.observations(root,src,states[-1].ids)
    v=views(*obs)
    h=field.measure(obs[0]['observed_iq'])
    for state,row in zip(states,rows,strict=True):
        n=row['n']
        with np.load(prior/f'pred-{n}.npz',allow_pickle=False) as f:
            require(np.array_equal(f['ids'],ids) and tuple(f['support_ids'])==state.ids
                    and str(f['sid'])==row['sid'] and tuple(f['names'])==state.names
                    and f['arms'][0]==field.PRIMARY,'Mismatched nomination or observation')
            p,a,old=f['pred'],f['anchor'],f['scores'][:,0]
        def assess(ix):
            prob=state.posterior(tuple(z[ix] for z in v),tuple(z[ix] for z in h))
            return action(prob,p[ix],a[ix],old[ix])
        t=perf_counter()
        first=assess(slice(0,1))
        m=perf_counter()
        output=[assess(slice(j,j+64)) for j in range(0,len(ids),64)]
        values,summary=[np.concatenate(z) for z in zip(*output,strict=True)]
        require(np.allclose(first[0],values[:1],rtol=1.e-5,atol=1.e-6)
                and np.allclose(summary.sum(1),1.),'Cross-packet coupling')
        row.update(B1_detector_s=m-t,detector_s=perf_counter()-m)
        with (out/f'pred-{n}.npz').open('xb') as f:
            np.savez(f,ids=ids,names=state.names,sid=row['sid'],support_ids=state.ids,
                     arms=ARMS,pred=p,anchor=a,scores=values,posterior=summary)
        print('PROPER_DECISIONS',n,row['detector_s'],flush=True)
    write(out/'complete.json',dict(run=c['run_id'],space=POSITION,arms=ARMS,primary=PRIMARY,
          packets=len(ids),stages=rows,upstream=panel(c),base=c['detector_run'],
          probability_order=['correct_registered','wrong_registered','unregistered']))
    print('ALL_PREDICTIONS_FROZEN',flush=True)


if __name__=='__main__':
    run(*sys.argv[1:])
