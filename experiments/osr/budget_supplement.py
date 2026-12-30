"""Separate OSR-only enrollment-budget diagnostic; R148 and R120 remain at K20."""
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from time import perf_counter
import sys

import numpy as np
from experiments.pamf_phase2_practical.io import read,write,require
from experiments.pamf_phase2_practical.scalr_pilot import runtime
from .budget_supplement_build import gallery,config as verify_config
from .budget_interface import STAGES,POSITION,panel
from . import budget_temporal as prev,budget_blocks as blocks

PRIMARY='extra_support'
ARMS=(PRIMARY,'original_twenty','second_twenty','pooled_40','mean_40','last_40',
      'missing_40','lower_half_40','balanced_days','two_ensembles','named_40','static','anchor_lr')


def assemble(root,c,out,states,joint):
    main=root.parent/c['old_block_run']/'osr'
    require(c['old_block_run']==blocks.CONTROL and read(main/'complete.json')['primary']==blocks.PRIMARY,
            'Missing earlier twenty')
    expanded=[]
    ids=[]
    extras=[]
    for (n,key,tx,tokens,iq),(base,row) in zip(gallery(root.parent,c),states,strict=True):
        ids+=tokens.tolist()
        extra=tokens.reshape(-1,40)[:,20:].ravel()
        extras+=extra.tolist()
        require(np.array_equal(np.array(ids).reshape(n,40)[:,:20].ravel(),base.ids)
                and tuple(tx)==base.names[-len(tx):],'Changed classifier enrollment')
        chunk=iq.reshape(-1,40,2,256)
        obs=chunk[:,30:].reshape(-1,2,256)
        feature=joint(obs)
        packed={}
        with np.load(main/f'enrollment-{n}.npz',allow_pickle=False) as old:
            ix=np.arange(20*len(tx)).reshape(-1,20)[:,10:].ravel()
            require(np.array_equal(old['ids'][ix],extra.reshape(-1,20)[:,:10].ravel()) and
                    np.array_equal(old['x'][ix,-512:],chunk[:,20:30].reshape(-1,512)),
                    'Wrong supplemental day or order')
            for code,added in zip(('f','h','x'),feature,strict=True):
                shape=added.shape[1:]
                earlier=old[code][ix]
                paired=np.concatenate([t.reshape(-1,10,*shape) for t in (earlier,added)],axis=1)
                packed[code]=paired.reshape(-1,*shape)
        with (out/f'enrollment-{n}.npz').open('xb') as f:
            np.savez(f,ids=extra,names=tx,**packed)
        expanded.append((prev.Snapshot(base.names,tuple(extras),base.width),tuple(ids),key))
        row.update(verifier_count=len(ids),verifier_sid=key)
    return [main/'block-2',main/'block-3',out/'block-2',out/'block-3'],expanded


def claim(x):
    require(x.ndim==3 and x.shape[2]==8 and np.isfinite(x).all(),'Need two disjoint banks')
    left,right=np.split(x,2,axis=2)
    def se(v):
        return v.mean(2)-v.std(2,ddof=1)/np.sqrt(v.shape[2])
    mean=x.mean(2)
    a,b=se(left),se(right)
    grouped=np.stack([x[:,:,[0,1,4,5]],x[:,:,[2,3,6,7]]],axis=2)
    adverse=(grouped.sum(3)-grouped.max(3))/3.
    z=np.sort(x,axis=2)
    return np.stack(((a+b)/2,a,b,se(x),mean,mean,z[:,:,:7].mean(2),z[:,:,:4].mean(2),
                     adverse.mean(2),np.minimum(a,b)),axis=-1)


def measure(history,p,width):
    require(len(history)==len(width) and tuple(width)==STAGES[:len(history)] and
            all(x.shape==(len(p),n,8) for n,x in zip(width,history,strict=True)),
            'Wrong supplemental history')
    prior=None
    for x in history:
        now=claim(x)
        if prior is not None:
            old=prior.shape[1]
            now[:,:old]=np.minimum(now[:,:old],prior)
        prior=now
    z=prior.max(1)
    z[:,ARMS.index('last_40')]=history[-1].mean(2).max(1)
    i=np.arange(len(p))
    return np.column_stack((z,prior[i,p,0],history[-1][i,p,:4].mean(1),z[:,0])),prior[:,:,0]


def run(path,config):
    c,rt,root=runtime(config)
    verify_config(c)
    if path=='score':
        from .budget_score import score
        score(root,c,ARMS,PRIMARY)
        return
    require(path=='osr' and c['verifier']=='budget_supplement'
            and c['axis_ref']=='20261226-phase2-osr-continual-wisig-s2026092701-r47'
            and c['source_bank']=='20261029-phase3-star-representation-s2026092701-r01'
            and c['pair_seed']==2026122618,'Wrong verifier')
    origin,oldpaths=prev.frozen(root,c)
    params=blocks.front.basis(root,c)
    _,_,_,joint=blocks.front.frontend(c,rt,raw_adapter=blocks.history.encode,share_raw=True)
    print('PGT2_SMOKE_PASS',c['recovery_run'],flush=True)
    out=root/path
    out.mkdir()
    stages=prev.enroll(root,c,out,oldpaths)
    paths,expanded=assemble(root,c,out,stages,joint)
    t=perf_counter()
    with ProcessPoolExecutor(max_workers=2,mp_context=get_context('spawn')) as pool:
        tasks=[pool.submit(blocks.fit_block,out,b,params) for b in (2,3)]
        for task in tasks:
            task.result()
        for snap,tokens,key in expanded:
            n=len(snap.names)
            for i,d in enumerate(paths):
                with np.load(d/f'clock-{n}.npz',allow_pickle=False) as f:
                    require(tuple(f['names'])==snap.names and
                            np.array_equal(f['ids'],np.array(snap.ids)[blocks.block_ids(n,i)]),
                            'Missing, repeated or shifted supplement')
        fit_s=perf_counter()-t
        print('FORTY_FROZEN',fit_s,flush=True)
        tasks=[pool.submit(blocks.predict_block,out,b,source=origin) for b in (2,3)]
        for task in tasks:
            task.result()
    history=[]
    for (snap,tokens,key),inputs in zip(expanded,prev.inputs(root,c,stages,origin,oldpaths),strict=True):
        stage,row,ids,raw,p,a,base,ep=inputs
        require(not set(ids).intersection(tokens),'Support-query overlap')
        n=row['n']
        ext=blocks.at_stage(paths,snap,n,ids)
        history.append(np.concatenate([raw.sum(3),ext.sum(3)],axis=2)+np.tanh(.5*ep)[:,None,None])
        t=perf_counter()
        sample=measure([x[:1] for x in history],p[:1],stage.width)[0]
        mid=perf_counter()
        scores,values=measure(history,p,stage.width)
        elapsed=perf_counter()-mid
        k=STAGES.index(n)
        row['B1_detector_s']=mid-t+sum(read(s/'inference.json')[k]['B1_s'] for s in paths)
        row['detector_s']=elapsed+sum(read(s/'inference.json')[k]['score_s'] for s in paths)
        row['detector_bytes']+=sum(read(s/'registration.json')[k]['state_bytes'] for s in paths)
        require(np.isfinite(scores).all() and np.allclose(scores[:1],sample)
                and np.allclose(base,scores[:,ARMS.index('static')]),'Wrong K20 comparator')
        with (out/f'pred-{n}.npz').open('xb') as f:
            np.savez(f,ids=ids,names=stage.names,sid=row['sid'],support_ids=stage.ids,
                     verifier_ids=tokens,verifier_sid=key,arms=ARMS,pred=p,anchor=a,scores=scores,per_name=values)
    write(out/'complete.json',dict(run=c['run_id'],space=POSITION,arms=ARMS,primary=PRIMARY,
          packets=len(ids),stages=[r for _,r in stages],upstream=panel(c),base=c['block_run'],
          verifier_shots=40,classifier_shots=20,verifier_capsule=c['osr_capsule'],
          extra_paths=[str(d) for d in paths],fit_s=fit_s))
    print('ALL_PREDICTIONS_FROZEN',flush=True)


if __name__=='__main__':
    run(*sys.argv[1:])
