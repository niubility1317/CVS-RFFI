"""Cross-fitted risk of correct, wrong-name and unknown acceptance for a fixed R148 proposal."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
import os
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit,softmax,logsumexp
from experiments.pamf_phase2_practical.io import read,write,require
from experiments.pamf_phase2_practical.scalr_pilot import runtime
from .budget_interface import check,panel,published,STAGES,POSITION,support
from . import budget_replay as replay,budget_episode as episode,budget_quotient as field
from .budget_information import DETECTORS
from .budget_density import train,apply

PRIMARY='balanced_decision'
ARMS=(PRIMARY,'membership','genuine','one_component','protected','member_protected',
      'same_prior','field','anchor_lr')
VERSION='registration-risk-v1'


def cpu_smoke(c,rt,api):
    """Real frozen weights, no source examples, no queries. All fitted evaluation is CPU-only."""
    import torch
    from experiments.pamf_phase2_practical.io import activate
    from experiments.pamf_phase2_practical.trisig_source import load
    from experiments.pamf_phase2_practical.teacher_features import AdaptiveResidualBridge
    from experiments.pamf_phase2_practical.r42_suite_worker import orbit_features
    from .aligned_pagr import restore
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='','No GPU assigned to the risk estimator')
    torch.set_num_threads(1)
    project=Path(rt['project'])
    src=project/'runs'/c['parent']/'sources'/f"s{c['seed']}"
    selection=read(src/'source_selection.json')
    done=read(src/'suite_source_complete.json')
    require(done['status']=='R42_SOURCE_READY' and done['model_seed']==c['seed']
            and selection['status']=='SOURCE_FROZEN' and selection['target_eligible']
            and all(selection[k]==0 for k in ('target_reads','query_reads','U_truth_reads','F_updates',
                                               'G_updates','source_new_optimizer_updates')),'Wrong mapping')
    activate(rt)
    reader=load(rt,c['seed'],'cpu')['reader']
    bridge=AdaptiveResidualBridge.load(src/'source_orbit_cca.npz')
    net=api.dual.load_pgt2(c,rt,'cpu',aligned_run=c['recovery_run'])
    probe=np.random.default_rng(0).normal(size=(2,2,256)).astype('f')
    rec=restore(net,probe,2)
    columns=api.head_columns(read(rt['source_contract'])['classes'],rt['old_classes'])
    for x in (probe,rec):
        features,_=orbit_features(reader,x,'cpu',2,True)
        v=bridge.transform(features,restored=False,old_columns=columns)
        require(all(np.isfinite(z).all() for z in v.values()) and v['teacher_probs'].shape==(2,6),
                'Real checkpoint smoke failed')
    require(np.allclose(rec[:1],restore(net,probe[:1],1),rtol=.001,atol=.001),'Nonlocal restoration')
    print('NO_QUERY_SMOKE_PASS',c['seed'],flush=True)
    print('PGT2_SMOKE_PASS',c['recovery_run'],flush=True)
    return selection['K1_rule']


def designate(y,half):
    require(half in (0,1) and np.array_equal(y,np.repeat(np.unique(y),20)),
            'Two ten-record reference halves required')
    return tuple(np.arange(len(y)).reshape(-1,20)[:,b*10:(b+1)*10].ravel() for b in (half,1-half))


def condition_fit(X,y):
    """Each name sees the same coefficients. There is no per-identity intercept."""
    mu=X.mean((0,1))
    sd=np.maximum(X.std((0,1)),1.e-5)
    z=np.clip((X-mu)/sd,-5.,5.)
    n=len(y)
    def cost(w):
        raw=z@w
        val=logsumexp(raw,axis=1)-raw[np.arange(n),y]
        diff=softmax(raw,axis=1)
        diff[np.arange(n),y]-=1.
        return val.mean()+.005*w@w,np.einsum('bi,bij->j',diff,z)/n+.01*w
    opt=minimize(cost,np.zeros(z.shape[-1]),method='L-BFGS-B',jac=True,options={'maxiter':300})
    require(opt.success and np.isfinite(opt.x).all(),'Nonfinite name probability calibration')
    return np.stack((mu,sd,opt.x))


def condition(x,theta):
    return softmax(np.clip((x-theta[0])/theta[1],-5.,5.)@theta[2],axis=1)


def features(api,state,reference,probe):
    z=state.evaluate(*probe,controls=False)
    names=state.registration.names
    raw=np.stack([z[k] for k in ('rank_paired','rank_direct','raw','pagr','pooled','free_paired')],axis=2)
    require(raw.shape[1:]==(len(names),6) and np.isfinite(raw).all(),'Unexpected R148 support readout')
    g=api.protected.views(*probe)
    ref=state.registration.combined.support
    n=len(names)
    physical=field.similarity(field.measure(probe[0]['observed_iq']),reference)
    data=np.concatenate((episode.evidence(g,ref),physical),axis=2).reshape(len(raw),n,10,-1)
    avg=data.mean(2)
    tail=np.partition(data,-3,axis=2)[:,:,-3:].mean(2)
    parts=np.concatenate((raw,avg,tail),axis=2)
    centered=parts-parts.mean(1,keepdims=True)
    rel=centered/np.sqrt(np.mean(centered*centered,axis=1,keepdims=True)+1.e-8)
    profile=np.concatenate((rel,(parts==parts.max(1,keepdims=True)).astype(float)),axis=2)
    s=rel[:,:,:6]
    choice=api._decisions(raw[:,:,0],names)[0]
    top=np.sort(s,axis=1)[:,-2:]
    agreement=np.column_stack((s[np.arange(len(s)),choice],top[:,1]-top[:,0],
                     (raw[np.arange(len(raw)),choice]==raw.max(1)).astype(float)))
    return data,profile,agreement


def membership(v):
    r,h,_=episode.summaries(v)
    return np.column_stack((r,h))


def trials(api,origin,rosters,rule,half,out):
    state=None
    kinds=[]
    measurements=[]
    for n,sid,names,ids,y in rosters:
        t=perf_counter()
        with np.load(origin/f'support-{n-6}.npz',allow_pickle=False) as f:
            require(str(f['sid'])==sid and np.array_equal(f['ids'],ids) and f['names'].tolist()[-len(names):]==names,
                    'Enrollment support replay changed')
            a,b=({k[2:]:f[k] for k in f if k.startswith(key)} for key in ('a_','b_'))
            b['observed_iq']=a['observed_iq']
        train_idx,valid_idx=designate(y,half)
        train_pair=tuple(replay.take(f,train_idx) for f in (a,b))
        held=tuple(replay.take(f,valid_idx) for f in (a,b))
        require(not set(ids[train_idx])&set(ids[valid_idx]),'Calibration probe in own gallery')
        negative=None
        if state is not None:
            old,old_ref=kinds[-1]
            require(not set(ids)&set(state.ids),'Prior gallery contains the arriving identities')
            data,_,summary=features(api,old,old_ref,held)
            negative=np.column_stack((membership(data),summary))
        state=api.SharedBudget.extend(state,10,names,train_pair,y[train_idx],ids[train_idx],rule,
                                      f'{sid}/inner-{half}')
        model=api.protected.ProtectedBudget.prepare(state)
        support_iq=state.combined.support[0]
        # The native frequency estimate is invariant to common positive input scale.
        ref=field.measure(np.stack((support_iq.real,support_iq.imag),axis=1))
        kinds.append((model,ref))
        file=out/f'fold-{half}-{n}.npz'
        state.save_delta(file,*train_pair)
        if not measurements:
            pending=held
        else:
            pending=tuple({k:np.concatenate((prev[k],cur[k])) for k in prev}
                          for prev,cur in zip(pending,held,strict=True))
        values=features(api,model,ref,pending)
        truth=np.repeat(np.arange(n),10)
        require(len(values[0])==len(truth)==len(state.ids),'Incomplete held probe roster')
        measurements.append((values,truth,negative))
        print('CALIBRATION_FOLD',half,n,len(truth),0 if negative is None else len(negative),
              perf_counter()-t,flush=True)
    return kinds,measurements

@dataclass(frozen=True)
class Policy:
    names: tuple
    ids: tuple
    synthetic: np.ndarray
    arrivals: np.ndarray
    identity: np.ndarray

    def posterior(self,data):
        v,profile,summary=data
        x=membership(v)
        a=apply(x,self.synthetic)
        b=apply(np.column_stack((x,summary)),self.arrivals) if len(self.arrivals) else a
        n=len(self.names)
        # The six initial anchors give weight to counterfactual supervision.
        member=expit((6*a+(n-6)*b)/n)
        return member,condition(profile,self.identity),expit(a)

    def save(self,file):
        with file.open('xb') as f:
            np.savez(f,version=VERSION,names=self.names,ids=self.ids,synthetic=self.synthetic,
                     arrivals=self.arrivals,identity=self.identity)

    @classmethod
    def load(cls,file,names,ids):
        with np.load(file,allow_pickle=False) as f:
            require(str(f['version'])==VERSION and tuple(f['names'])==names and tuple(f['ids'])==ids,
                    'Wrong policy version or enrolled devices')
            return cls(names,ids,f['synthetic'],f['arrivals'],f['identity'])


def calibrate(c,out,rosters,experiments):
    past=[]
    new=[]
    names=[]
    assigned=[]
    states=[]
    rows=[]
    prior=None
    for index,(n,sid,tx,ids,y) in enumerate(rosters):
        t=perf_counter()
        names+=tx
        assigned+=ids.tolist()
        pairs=[e[1][index] for e in experiments]
        signals,raw,extra=[np.concatenate(x) for x in zip(*(r[0] for r in pairs),strict=True)]
        truth=np.concatenate([r[1] for r in pairs])
        other=(truth+1+np.arange(len(truth))%(n-1))%n
        positive=membership(episode.omit(signals,other))
        negative=membership(episode.omit(signals,truth))
        synthetic=train(np.concatenate((positive,negative)),np.repeat([True,False],len(truth)))
        if n>6:
            arrival=np.concatenate([v[2] for v in pairs])
            new.append(arrival)
            # Each fold has ten held probes per class; draw positive rows across BOTH folds.
            qty=len(arrival)//2
            half=len(prior)//2
            positions=np.arange(qty)*half//qty
            past.append(prior[np.r_[positions,positions+half]])
            arrivals=train(np.concatenate((*past,*new)),np.repeat([True,False],sum(map(len,new))))
        else:
            arrivals=np.empty((0,0))
        prior=np.column_stack((membership(signals),extra))
        identity=condition_fit(raw,truth)
        model=Policy(tuple(names),tuple(assigned),synthetic,arrivals,identity)
        file=out/f'osr-{n}.npz'
        model.save(file)
        states.append(Policy.load(file,model.names,model.ids))
        probs=condition(raw,identity)
        rows.append(dict(n=n,sid=sid,count=len(assigned),detector_bytes=file.stat().st_size,
                         fit_policy_s=perf_counter()-t,actual_foreign=sum(map(len,new)),
                         held_names=int((raw[:,:,0].argmax(1)==truth).sum()),
                         fitted_identity_loss=float(-np.log(probs[np.arange(len(truth)),truth].clip(1.e-12)).mean())))
    return states,rows


def decision(pair,p,a,old):
    # Model averaging over two equally sized disjoint galleries, considered before the decision.
    known=np.mean([q[0] for q in pair],axis=0)
    joint=np.mean([q[1]*q[0][:,None] for q in pair],axis=0)
    i=np.arange(len(p))
    success=joint[i,p]
    wrong=known-success
    foreign=1.-known
    require(np.allclose(joint.sum(1),known) and min(success.min(),wrong.min(),foreign.min())>=-1.e-8,
            'Invalid state probabilities')
    # For equal prior weight of known and unknown populations, correct acceptance versus correct
    # rejection compares P(correct name) with P(not registered). Wrong-name acceptance has no reward.
    value=success-foreign
    synthetic=np.mean([q[2] for q in pair],axis=0)
    first=pair[0]
    output=np.column_stack((value,known-foreign,success-foreign-wrong,first[0]*(1+first[1][i,p])-1,
                  old+value,old+known-foreign,synthetic-(1.-synthetic),old,joint[i,a]-foreign))
    require(np.isfinite(output).all(),'Invalid decision')
    return output,np.column_stack((success,wrong,foreign))


def evaluate(api,state,models,pair):
    return [state.posterior(features(api,model,ref,pair)) for model,ref in models]


def run(path,config):
    c,rt,root=runtime(config)
    check(c)
    if path=='score':
        from .budget_score import score
        score(root,c,ARMS,PRIMARY)
        return
    require(path=='osr' and c['verifier']=='budget_risk' and c['cpu_only'] and
            c['detector_run']==DETECTORS[panel(c)],'Incompatible decision family')
    api=published(rt['project'],c,'scalr_pooled_run')
    rule=cpu_smoke(c,rt,api)
    origin=replay.reference_state(c,root)
    prior=root.parent/c['detector_run']/'osr'
    meta=read(prior/'complete.json')
    require(meta['upstream']==panel(c) and meta['primary']=='field_alignment'
            and meta['base']==c['block_run'] and meta['space']==POSITION,'Wrong physical comparator')
    out=root/path
    out.mkdir()
    rosters=[]
    for n,sid,tx,ids,y,x in support(root.parent,c):
        with np.load(origin/f'support-{n-6}.npz',allow_pickle=False) as f:
            require(np.array_equal(f['ids'],ids) and np.array_equal(f['a_observed_iq'],x),
                    'Changed support data')
        rosters.append((n,sid,tx,ids,y))
    t=perf_counter()
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs=[pool.submit(trials,api,origin,rosters,rule,i,out) for i in (0,1)]
        training=[j.result() for j in jobs]
    states,rows=calibrate(c,out,rosters,training)
    fit_s=perf_counter()-t
    print('ALL_RISK_STATES_FROZEN',fit_s,flush=True)
    ids,features_by_path=replay.observations(root,origin,states[-1].ids)
    for index,(state,row) in enumerate(zip(states,rows,strict=True)):
        n=row['n']
        models=[j[0][index] for j in training]
        with np.load(prior/f'pred-{n}.npz',allow_pickle=False) as f:
            require(np.array_equal(f['ids'],ids) and tuple(f['support_ids'])==state.ids
                    and str(f['sid'])==row['sid'] and tuple(f['names'])==state.names
                    and f['arms'][0]=='field_alignment','Mismatched nomination')
            p,a,old=f['pred'],f['anchor'],f['scores'][:,0]
        def assess(ix):
            pair=tuple(replay.take(v,ix) for v in features_by_path)
            return decision(evaluate(api,state,models,pair),p[ix],a[ix],old[ix])
        tick=perf_counter()
        probe=assess(slice(0,1))
        mid=perf_counter()
        data=[assess(slice(j,j+96)) for j in range(0,len(ids),96)]
        result,posterior=[np.concatenate(x) for x in zip(*data,strict=True)]
        require(np.allclose(probe[0],result[:1],rtol=1.e-5,atol=1.e-6)
                and np.allclose(posterior.sum(1),1.),'Cross-packet coupling')
        row.update(B1_detector_s=mid-tick,detector_s=perf_counter()-mid)
        with (out/f'pred-{n}.npz').open('xb') as f:
            np.savez(f,ids=ids,names=state.names,sid=row['sid'],support_ids=state.ids,arms=ARMS,
                     pred=p,anchor=a,scores=result,posterior=posterior)
        print('RISK_PREDICTED',n,row['detector_s'],flush=True)
    write(out/'complete.json',dict(run=c['run_id'],space=POSITION,arms=ARMS,primary=PRIMARY,packets=len(ids),
          stages=rows,upstream=panel(c),base=c['detector_run'],fit_s=fit_s,
          probability_order=['correct_registered','wrong_registered','unregistered']))
    print('ALL_PREDICTIONS_FROZEN',flush=True)


if __name__=='__main__':
    run(*sys.argv[1:])
