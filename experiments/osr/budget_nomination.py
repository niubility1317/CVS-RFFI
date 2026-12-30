"""Conditional value of a frozen closed-set nomination given independent gallery evidence."""
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter
import sys

import numpy as np
from scipy.special import logsumexp,softmax
from scipy.optimize import minimize

from experiments.pamf_phase2_practical.io import read,write,require
from experiments.pamf_phase2_practical.scalr_pilot import runtime
from . import budget_temporal as timeline,budget_quotient as field,budget_oob as oob
from . import budget_replay as replay,budget_differential as differential
from .budget_risk import cpu_smoke,designate
from .budget_information import load_inputs
from .budget_density import apply
from .budget_episode import omit
from .budget_interface import check,POSITION,panel,published,support,original,FIRST

VERSION='conditional-nomination-v1'
PRIMARY='nomination_evidence'
ARMS=(PRIMARY,'actual_arrivals','omission_only','membership','true_v_unknown','standalone',
      'signature_evidence','signature','field','anchor_lr')
REFERENCES={True:'20261230-phase2-osr-budget-wisig-s2026092701-r281',
            False:'20261230-phase2-osr-budget-wisig-s2026092701-r282'}


def enrollment_scores(api,source,rosters,rule,half,out):
    """Opposite K10 probes, never scored against a gallery containing their own record."""
    state=None
    data=[]
    for n,sid,names,ids,y in rosters:
        t=perf_counter()
        with np.load(source/f'support-{n-6}.npz',allow_pickle=False) as f:
            require(str(f['sid'])==sid and np.array_equal(f['ids'],ids)
                    and f['names'].tolist()[-len(names):]==names,'Registration order changed')
            a,b=({k[2:]:f[k] for k in f if k.startswith(pre)} for pre in ('a_','b_'))
            b['observed_iq']=a['observed_iq']
        bank,probe=designate(y,half)
        enroll=tuple(replay.take(d,bank) for d in (a,b))
        probes=tuple(replay.take(d,probe) for d in (a,b))
        require(not set(ids[bank])&set(ids[probe]),'Non-independent calibration')
        def score(model,q):
            result=model.evaluate(*q,controls=False)
            return np.stack([result['rank_paired'],result['pooled']],axis=2)
        if state is None:
            new=np.empty((0,0,2))
            held=probes
            keys=ids[probe]
        else:
            require(not set(ids)&set(state.ids),'Incoming identity present before registration')
            new=score(model,probes)
            held=tuple({k:np.concatenate((before[k],now[k])) for k in now}
                       for before,now in zip(held,probes,strict=True))
            keys=np.concatenate((keys,ids[probe]))
        state=api.SharedBudget.extend(state,10,names,enroll,y[bank],ids[bank],rule,f'{sid}/fold-{half}')
        model=api.protected.ProtectedBudget.prepare(state)
        registered=score(model,held)
        require(registered.shape==(10*n,n,2) and np.isfinite(registered).all()
                and np.isfinite(new).all() and not set(keys)&set(state.ids),'Invalid replay scores')
        with (out/f'held-{half}-{n}.npz').open('xb') as f:
            np.savez(f,version=VERSION,sid=sid,names=state.names,probe=keys,train_ids=state.ids,
                     arrivals=new,known=registered)
        data.append((registered,new))
        print('CLOSED_FOLD',half,n,len(keys),len(new),perf_counter()-t,flush=True)
    return data


def matched(raw,indices,bank):
    # R254/255 store three scores per held support, ordered by increasing K5 block
    # number after removing its own. Take exactly the two in the opposite half.
    kept=np.array([[b for b in range(4) if b!=j] for j in range(4)])
    global_blocks=kept[indices%20//5]
    keep=global_blocks//2==bank
    require((keep.sum(1)==2).all(),'Probe belongs to an active block')
    h=raw[indices].transpose(0,2,1,3)
    return h[keep].reshape(len(indices),2,raw.shape[1],2).transpose(0,2,1,3)


def observed(closed,raw,physical,gradient):
    # The first two columns are supplied by the frozen classifier. No global
    # distances, program-specific threshold or user-provided device id is used.
    agg=timeline.lower(raw.sum(3))
    return np.concatenate((closed,agg[:,:,None],raw.mean(2),physical.mean(2),gradient.mean(2)),axis=2)


def descriptors(data,proposal=None):
    n=data.shape[1]
    r=np.arange(len(data))
    z=(data-data.mean(1,keepdims=True))/np.sqrt(data.var(1,keepdims=True)+1.e-7)
    p=z[:,:,0].argmax(1) if proposal is None else proposal
    t=z[:,:,2].argmax(1)
    v=z[:,:,2:]
    z0=z[:,:,:2]
    def stat(a):
        ordered=np.sort(a,axis=1)
        logp=a-logsumexp(a,axis=1,keepdims=True)
        ent=-np.sum(np.exp(logp)*logp,axis=1)/np.log(n)
        return np.column_stack((ordered[:,-1],ordered[:,-1]-ordered[:,-2],ent))
    score=data[:,:,2]
    # Nuisance controls include the activation and clock evidence at the verifier witness.
    base=np.column_stack((score.mean(1),score.max(1),score.std(1),stat(v[:,:,:1]),v[r,t]))
    aligned=np.column_stack((stat(z0),v[r,p],z0[r,t],(p==t).astype(float),
                  (z0[:,:,0].argmax(1)==z0[:,:,1].argmax(1)).astype(float),
                  (v*z0[:,:,:1]).mean(1)))
    return np.column_stack((base,aligned)),p,base.shape[1]


def example(data,y):
    x,p,cut=descriptors(data)
    # 0 correct, 1 known but wrongly named, 2 foreign.
    label=np.where(y<0,2,(p!=y).astype(int))
    return x,label,cut


def synthetic(data,y):
    n=data.shape[1]
    other=(y+1+np.arange(len(y))%(n-1))%n
    positive=example(omit(data,other),y-(other<y))
    negative=example(omit(data,y),np.full(len(y),-1))
    return positive,negative


def fit(records,mode,with_nomination):
    # Each event receives weight proportional to the number of actual arrivals.
    # Known and foreign groups each carry half of that event's weight.
    X=[]
    labels=[]
    weights=[]
    for positive,negative in records:
        for data,y,cut in (positive,negative):
            keep=(y!=1) if mode=='true_v_unknown' else np.ones(len(y),bool)
            require(keep.sum()>0,'No honest calibration samples')
            X.append(data[keep] if with_nomination else data[keep,:cut])
            labels.append((y[keep]!=2) if mode=='member' else (y[keep]==0))
            weights.append(np.full(int(keep.sum()),len(negative[1])/keep.sum()))
    x=np.concatenate(X)
    y=np.concatenate(labels).astype(float)
    w=np.concatenate(weights)
    w/=w.sum()
    mu=w@x
    scale=np.sqrt(w@((x-mu)**2)).clip(1.e-5)
    a=np.clip((x-mu)/scale,-6.,6.)
    def cost(beta):
        z=a@beta[:-1]+beta[-1]
        diff=(1./(1.+np.exp(-np.clip(z,-500.,500.)))-y)*w
        return w@(np.logaddexp(0.,z)-z*y)+.005*beta[:-1]@beta[:-1],np.r_[a.T@diff+.01*beta[:-1],diff.sum()]
    result=minimize(cost,np.zeros(x.shape[1]+1),method='L-BFGS-B',jac=True,options={'maxiter':300})
    require(result.success and np.isfinite(result.x).all(),'Conditional risk fit failed')
    return np.stack((mu,scale,result.x[:-1],np.full_like(mu,result.x[-1])))

def train_policy(known,novel,chronology,previous):
    n=known.shape[1]
    y=np.arange(len(known))//20
    simulated=synthetic(known,y)
    if previous is not None:
        chronology.append((previous,example(novel,np.full(len(novel),-1))))
    actual=chronology or [simulated]
    params=tuple(fit(group,mode,flag) for group in ([simulated],actual)
                 for mode in ('decision','member','true_v_unknown') for flag in (False,True))
    return params,example(known,y)


def classify(terms,x,p,a,old,sig):
    z,_,cut=descriptors(x,p)
    alt=descriptors(x[:,:,[1,0,*range(2,x.shape[2])]],a)[0]
    n=x.shape[1]
    def evidence(z):
        logits=np.column_stack([apply(z if j%2 else z[:,:cut],g) for j,g in enumerate(terms)])
        all_live=logits.reshape(len(x),2,3,2)
        increment=all_live[:,:,:,1]-all_live[:,:,:,0]
        mixture=(increment[:,0]*6+increment[:,1]*(n-6))/n
        direct=(all_live[:,0,0,1]*6+all_live[:,1,0,1]*(n-6))/n
        return mixture,increment,direct
    mix,parts,direct=evidence(z)
    shift=np.tanh(mix*.5)
    result=np.column_stack((old+shift[:,0],old+np.tanh(parts[:,1,0]*.5),old+np.tanh(parts[:,0,0]*.5),
             old+shift[:,1],old+shift[:,2],direct,sig+shift[:,0],sig,old,old+np.tanh(evidence(alt)[0][:,0]*.5)))
    require(np.isfinite(result).all() and result.shape==(len(x),len(ARMS)),'Broken nomination adjustment')
    return result


def cross(physical,gradient,ids,allids,raw,closed,slot):
    # The row order is TX-major, 20 registrations per TX, including in the fresh batch.
    size=closed[0][slot].shape[1]
    require(raw.shape==(len(ids),size,3,2),'Misaligned held support')
    result=None
    for bank in (0,1):
        ix=np.arange(len(ids)).reshape(-1,20)[:,10*(1-bank):10*(2-bank)].reshape(-1)
        cols=np.arange(size*20).reshape(-1,20)[:,10*bank:10*(bank+1)].reshape(-1)
        require(not set(np.asarray(ids)[ix])&set(np.asarray(allids)[cols]),'Probe in reference fold')
        table=matched(raw,ix,bank)
        g=physical[ix][:,cols].reshape(len(ix),size,10,-1)
        h=gradient[ix][:,cols].reshape(len(ix),size,10,-1)
        z=observed(closed[bank][slot],table,g,h)
        if result is None:
            result=np.empty((len(ids),size,z.shape[-1]))
        result[ix]=z
    return result


def calibrate(out,rosters,states,folds,cal,features):
    models=[]
    history=[]
    previous=None
    old=0
    for j,((state,row),(_,_,_,ids,_),(physical,gradient)) in enumerate(zip(states,rosters,features,strict=True)):
        t=perf_counter()
        n,sid=row['n'],row['sid']
        known,new=oob.merge(cal,n,sid,state.ids,old)
        g=field.similarity(physical,physical)
        h=differential.similarity(gradient,gradient)
        closed=[f[j] for f in folds]
        trial=cross(g,h,state.ids,state.ids,known,closed,0)
        arrival=None
        if old:
            arrival=cross(g[-len(ids):],h[-len(ids):],ids,state.ids,new,closed,1)
        terms,previous=train_policy(trial,arrival,history,previous)
        file=out/f'conditional-{n}.npz'
        with file.open('xb') as f:
            np.savez(f,names=state.names,ids=state.ids,sid=sid,version=VERSION,
                     **{f'coeff{k}':q for k,q in enumerate(terms)})
        with np.load(file,allow_pickle=False) as f:
            require(str(f['version'])==VERSION and str(f['sid'])==sid and tuple(f['ids'])==state.ids
                    and tuple(f['names'])==state.names,'Wrong policy version')
            models.append(tuple(f[f'coeff{k}'] for k in range(12)))
        row['detector_bytes']+=file.stat().st_size
        row.update(fit_s=perf_counter()-t,unknown_count=sum(len(r[1][1]) for r in history),
                   actual_correct=int((previous[1]==0).sum()),held_probes=len(previous[1]))
        print('NOMINATION_FROZEN',n,row['unknown_count'],row['actual_correct'],flush=True)
        old=n
    return models


def run(path,config):
    c,rt,root=runtime(config)
    check(c)
    if path=='score':
        from .budget_score import score
        score(root,c,ARMS,PRIMARY)
        return
    require(path=='osr' and c['verifier']=='budget_nomination' and c['cpu_only']
            and c['signature_run']==REFERENCES[panel(c)==FIRST],'Wrong nomination setup')
    source=replay.reference_state(c,root)
    d,paths=timeline.frozen(root,c)
    cal,prior=load_inputs(root,c)
    sig=root.parent/c['signature_run']/'osr'
    meta=read(sig/'complete.json')
    require(meta['upstream']==panel(c) and meta['space']==POSITION and
            meta['base']==c['detector_run'] and meta['primary']==differential.PRIMARY,'Wrong differential bank')
    api=published(rt['project'],c,'scalr_pooled_run')
    rule=cpu_smoke(c,rt,api)
    out=root/path
    out.mkdir()
    states=timeline.enroll(root,c,out,paths)
    rosters=[]
    features=[]
    accumulated=[]
    for (n,sid,names,ids,y,x),(state,_) in zip(support(root.parent,c),states,strict=True):
        with np.load(source/f'support-{n-6}.npz',allow_pickle=False) as f:
            require(np.array_equal(f['ids'],ids) and np.array_equal(f['a_observed_iq'],x),'Wrong enrollment')
        with np.load(sig/f'response-{n}.npz',allow_pickle=False) as f:
            require(str(f['sid'])==sid and str(f['version'])==differential.VERSION and
                    tuple(f['names'])==state.names and tuple(f['ids'])==state.ids,'Wrong sensitivity bank')
            grad=tuple(f[f'd{k}'] for k in range(4))
        accumulated.append(x)
        features.append((field.measure(np.concatenate(accumulated)),grad))
        rosters.append((n,sid,names,ids,y))
    start=perf_counter()
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs=[pool.submit(enrollment_scores,api,source,rosters,rule,k,out) for k in (0,1)]
        folds=[j.result() for j in jobs]
    models=calibrate(out,rosters,states,folds,cal,features)
    fit_s=perf_counter()-start
    print('ALL_NOMINATIONS_FROZEN',fit_s,flush=True)
    cap,_=original(root.parent)
    with np.load(cap/'query.npz',allow_pickle=False) as f:
        require(set(f)=={'iq','ids'},'Unexpected packet fields')
        keys,observed_iq=f['ids'],f['iq']
    v=field.measure(observed_iq)
    with np.load(sig/'blind_response.npz',allow_pickle=False) as f:
        require(np.array_equal(f['ids'],keys) and str(f['version'])==differential.VERSION,'Wrong response order')
        q=tuple(f[f'd{i}'] for i in range(4))
    for info,terms,(ref,deriv) in zip(timeline.inputs(root,c,states,d,paths),models,features,strict=True):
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
                require(f['arms'][0]==(field.PRIMARY if folder==prior else differential.PRIMARY),'Wrong control')
                return f['scores'][:,0]
        closed,old,extra=map(controlled,(source,prior,sig))
        def predict(ix):
            m=len(ids[ix])
            g=field.similarity(tuple(t[ix] for t in v),ref).reshape(m,n,20,-1)
            h=differential.similarity(tuple(t[ix] for t in q),deriv).reshape(m,n,20,-1)
            x=observed(closed[ix],table[ix],g,h)
            return classify(terms,x,p[ix],a[ix],old[ix],extra[ix])
        tick=perf_counter()
        single=predict(slice(0,1))
        mid=perf_counter()
        scores=np.concatenate([predict(slice(j,j+96)) for j in range(0,len(ids),96)])
        require(np.allclose(single,scores[:1],atol=1.e-6,rtol=1.e-6),'Cross-packet coupling')
        row.update(B1_detector_s=mid-tick,detector_s=perf_counter()-mid)
        with (out/f'pred-{n}.npz').open('xb') as f:
            np.savez(f,ids=ids,names=state.names,sid=row['sid'],support_ids=state.ids,
                     pred=p,anchor=a,scores=scores,arms=ARMS)
        print('NOMINATION_PREDICTED',n,row['detector_s'],flush=True)
    write(out/'complete.json',dict(run=c['run_id'],space=POSITION,arms=ARMS,primary=PRIMARY,
          packets=len(ids),stages=[r for _,r in states],upstream=panel(c),base=c['detector_run'],
          signature=c['signature_run'],fit_s=fit_s))
    print('ALL_PREDICTIONS_FROZEN',flush=True)


if __name__=='__main__':
    run(*sys.argv[1:])
