"""Factor the K10 episode into five- and ten-shot roles on identical held-out records."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from . import scalr_dual as dual, scalr_pooled_run as prior
from .io import read, write, require
from .milkr.prior_fusion import head_columns
from .milkr.scalr_arrival_budget import ARMS, Panel, SESSIONS, subset
from .milkr import scalr_joint_residual as joint, scalr_balanced_slots as slots
from .milkr import scalr_anchored_rank as anchor
from .r42_suite_worker import _decisions
from .scalr_cross_pool import paired_features
from .scalr_shared_run import context


MODULE='experiments.pamf_phase2_practical.scalr_arrival_budget_run'


SOLVERS={
    'arrival_budget':(Panel, ARMS, 'new_more', 'new_direct'),
    'joint_residual':(joint.Joint, joint.ARMS, 'joint_paired', 'joint_direct'),
    'balanced_slots':(slots.Balanced, slots.ARMS, 'slot_paired', 'slot_direct'),
    'anchored_rank':(anchor.Anchored, anchor.ARMS, 'keep_paired', 'keep_direct'),
}


def check(cfg):
    filename = ('pamf_phase2_scalr_pooled_budget_20261230.json' if cfg['seed']==2026092701
                else 'pamf_phase2_scalr_cross_budget_20261230.json')
    parent=read(Path(__file__).parents[2]/'configs'/filename)
    prior.check(parent)
    units=[u for u in parent['units'] if u['k']==10]
    solver=cfg.get('solver')
    require(solver in SOLVERS,'Unknown registration method')
    _,arms,key,_=SOLVERS[solver]
    require(cfg['run_id']!=parent['run_id'] and cfg==dict(parent,run_id=cfg['run_id'],
            units=units,solver=solver,arms=list(arms),primary=key,
            paths=['EXPOSURE'],budget_parent=parent['run_id']),
            'Changed aligned K10 episode, labels, method or receiver')


def enroll(rt,u,cap,old,dest,device,rule,*,model=Panel):
    iq=np.load(cap/'received.npy',mmap_mode='r',allow_pickle=False)
    prev=None
    seen=[]
    states=[]
    total=0
    for i,n in enumerate(SESSIONS):
        spec,names,ix,ids,y=prior.stage(cap,old,u,i)
        start=len(seen)//10
        offset=len(seen)
        require(list(names[:6])==rt['old_classes'] and (prev is None or
                (prev.primary.first.names==names[:start] and np.array_equal(seen,ids[:offset]))),
                'Changed support history')
        tick=perf_counter()
        take=np.arange(offset,len(ids))
        if model is not Panel and not offset:
            take=take[take%10<5]
        pair=dual.mapped(*device,iq[ix[take]],5)
        feature_s=perf_counter()-tick
        tick=perf_counter()
        args=(prev,names[start:],pair,y[take],ids[take],rule,spec['split_id'])
        if model is not Panel:
            state,active=model.extend(*args),pair
        else:
            state,active=Panel.extend(*args)
        fit_s=perf_counter()-tick
        expected=np.r_[np.flatnonzero(np.arange(60)%10<5),np.arange(60,len(ids))]
        require(np.array_equal(state.primary.ids,ids[expected]),'Primary read the wrong support subset')
        target=dest/f'arrival-{n}.npz'
        state.primary.save_delta(target,*active)
        total+=target.stat().st_size
        row=dict(n=n,sid=spec['split_id'],support=len(expected),old_support=30,new_support=n*10,
                 envelope=len(ids),feature_s=feature_s,fit_s=fit_s,state_bytes=total)
        states.append((state,spec,row))
        prev=state
        seen=ids.tolist()
        print('REGISTERED',u['pool'],u['rx'],n,len(expected),len(ids),flush=True)
    return states


def evaluate(state,features,pos,row):
    names=state.primary.first.names
    arms,key,direct=next(info[1:] for info in SOLVERS.values() if type(state) is info[0])
    parts=[]
    t=perf_counter()
    for j in range(0,len(pos),128):
        a,b=(subset(view,pos[j:j+128]) for view in features)
        v=state.evaluate(a,b)
        if not j:
            single=tuple(subset(view,slice(0,1)) for view in (a,b))
            begin=perf_counter()
            demo=state.primary.predict_one(*single)
            row['one_s']=perf_counter()-begin
            for k,arm in (('scores',key),('direct',direct),('raw','raw'),('restored','pagr')):
                require(np.allclose(demo[k],v[arm][0],rtol=1.e-7,atol=1.e-7),'Single-packet output changed')
        p={}
        for arm in arms:
            scores=v[arm]
            require(scores.shape==(len(a['observed_iq']),len(names)) and np.isfinite(scores).all(),
                    'Invalid decision scores')
            p[arm],p['old_'+arm]=_decisions(scores,names)
            if len(names)>6:
                p['new_'+arm]=_decisions(scores[:,6:],names[6:])[0]+6
        parts.append(p)
    row.update(count=len(pos),decision_s=perf_counter()-t)
    return {k:np.concatenate([r[k] for r in parts]) for k in parts[0]}


def predict(cfg,rt,root,u):
    import torch
    reader,bridge,rule=dual._freeze(cfg,rt)
    net=dual.load_pgt2(cfg,rt,'cuda:0',aligned_run=dual.E_RUN)
    probe=np.random.default_rng(0).normal(size=(2,2,256)).astype('float32')
    require(np.allclose(dual.restore(net,probe,2)[:1],dual.restore(net,probe[:1],1),
                        atol=.001,rtol=.001),'Cross-packet coupling')
    print('PGT2_SMOKE_PASS',u['rx'],flush=True)
    before=[[v.clone() for v in m.state_dict().values()] for m in (reader,net)]
    cols=head_columns(read(rt['source_contract'])['classes'],rt['old_classes'])
    device=(reader,bridge,net,cols)
    cap,old=prior.task(cfg,rt,root,u)
    dest=prior.leaf(root,u)
    dest.mkdir(parents=True,exist_ok=False)
    states=enroll(rt,u,cap,old,dest,device,rule,model=SOLVERS[cfg['solver']][0])
    tick=perf_counter()
    last=prior.query(old,states[-1][1])
    x=np.load(cap/'received.npy',mmap_mode='r',allow_pickle=False)[last]
    features,rho=paired_features(*device,x,rt['batch_size'])
    feature_s=perf_counter()-tick
    lookup={v:i for i,v in enumerate(last)}
    print('FEATURES',u['pool'],u['rx'],len(last),flush=True)
    for state,spec,row in states:
        ids=prior.query(old,spec)
        pos=np.asarray([lookup[v] for v in ids])
        pred=evaluate(state,features,pos,row)
        n=row['n']
        with (dest/f'pred-{n}.npz').open('xb') as stream:
            np.savez_compressed(stream,ids=ids,names=state.primary.first.names,sid=spec['split_id'],
                                coherence=rho[pos],**pred)
        print('PREDICTED',u['pool'],u['rx'],n,len(ids),flush=True)
    for model,frozen in zip((reader,net),before,strict=True):
        require(all(torch.equal(a,b) for a,b in zip(model.state_dict().values(),frozen,strict=True)),
                'Frozen front end changed')
    write(dest/'complete.json',dict(rows=[s[-1] for s in states],query_s=feature_s,
          capsule_id=u['capsule_id'],model=cfg['aligned'],seed=cfg['seed'],k=10,
          truth_read=False,query_fit=False,peak_mib=torch.cuda.max_memory_reserved()/2**20))


def verify(cfg,rt,root):
    for u in cfg['units']:
        cap,old=prior.task(cfg,rt,root,u)
        final=prior.leaf(root,u)
        done=read(final/'complete.json')
        require(done['capsule_id']==u['capsule_id'] and done['k']==10 and not done['query_fit']
                and not done['truth_read'] and done['model']==cfg['aligned']
                and done['seed']==cfg['seed'],'Changed episode')
        enrolled=[]
        for i,(n,row) in enumerate(zip(SESSIONS,done['rows'],strict=True)):
            spec,names,ix,ids,y=prior.stage(cap,old,u,i)
            q=prior.query(old,spec)
            with np.load(final/f'arrival-{n}.npz',allow_pickle=False) as s:
                enrolled.extend(s['ids'].tolist())
                expect=np.r_[ids[:60].reshape(6,10)[:,:5].ravel(),ids[60:]]
                require(np.array_equal(enrolled,expect) and len(enrolled)==row['support']==30+10*n
                        and str(s['sid'])==spec['split_id'] and np.array_equal(s['names'],names),
                        'Changed deployment support')
            with np.load(final/f'pred-{n}.npz',allow_pickle=False) as f:
                require(str(f['sid'])==row['sid']==spec['split_id'] and n==row['n'] and
                        np.array_equal(q,f['ids']) and np.array_equal(f['names'],names)
                        and len(q)==row['count'],'Wrong prefix')
                for arm in cfg['arms']:
                    for prefix,lo,hi in [('',0,6+n),('old_',0,6)]+([('new_',6,n+6)] if n else []):
                        a=f[prefix+arm]
                        require(a.shape==q.shape and ((a>=lo)&(a<hi)).all(),'Invalid nomination')
                if cfg['solver']=='anchored_rank':
                    for new,ref in [('keep_paired','new_more'),('keep_direct','new_direct')]:
                        x,y=f[new],f[ref]
                        require(np.array_equal(x<6,y<6) and np.array_equal(x[y<6],y[y<6])
                                and np.array_equal(f['old_'+new],f['old_'+ref]),
                                'A protected initial identity or group assignment changed')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('op',choices=['launch','predict','score'])
    parser.add_argument('--config',required=True)
    parser.add_argument('--index',type=int)
    parser.add_argument('--path')
    args=parser.parse_args()
    cfg,rt,root=context(args.config)
    check(cfg)
    if args.op=='launch':
        from .scalr_shared_dispatch import launch
        launch(args.config,module=MODULE,verify_rows=verify,live_queue=cfg['solver'] in ('arrival_budget','anchored_rank'))
    elif args.op=='predict':
        require(0<=args.index<len(cfg['units']) and args.path=='EXPOSURE','Unknown row')
        predict(cfg,rt,root,cfg['units'][args.index])
    else:
        from .scalr_pooled_score import score
        score(cfg,rt,root)


if __name__=='__main__':
    main()
