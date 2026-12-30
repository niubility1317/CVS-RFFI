"""Read-only replay of R244 support deltas and matching blind per-packet upstream outputs."""
from pathlib import Path
from time import perf_counter
import sys
import numpy as np

from experiments.pamf_phase2_practical.scalr_pilot import runtime
from experiments.pamf_phase2_practical.io import read,write,require
from .budget_interface import POSITION,STAGES,panel,original,support,check,published
from .budget_membership import device,take
from . import budget_density as reference,budget_whitening,budget_episode


def method(c):
    if c['verifier']=='budget_cross_day':
        from . import budget_cross_day
        require(c.get('dates')==['2021_03_08','2021_03_01'],'Cross-day score requires both dates')
        return budget_cross_day
    return {'budget_whitening':budget_whitening,'budget_episode':budget_episode}[c['verifier']]


def reference_state(c,root):
    check(c)
    d=root.parent/panel(c)/'osr'
    done=read(d/'complete.json')
    require(c['replay']==panel(c) and done['run']==panel(c) and done['space']==POSITION
            and done['arms']==list(reference.ARMS) and [r['sid'] for r in done['stages']]==c['splits']
            and [r['n'] for r in done['stages']]==list(STAGES),'Mismatched prior predictions')
    return d


def enroll(c,root,d,views,method,out):
    data=None
    known=[]
    enrolled=[]
    states=[]
    for n,sid,names,ids,y,x in support(root.parent,c):
        known+=names
        enrolled+=ids.tolist()
        with np.load(d/f'support-{n-6}.npz',allow_pickle=False) as f:
            require(str(f['sid'])==sid and np.array_equal(f['ids'],ids) and int(f['k'])==c['shots']
                    and f['names'].tolist()==known and np.array_equal(f['a_observed_iq'],x),
                    'R148 registration changed')
            a,b=({k[2:]:f[k] for k in f if k.startswith(prefix)} for prefix in ('a_','b_'))
            b['observed_iq']=a['observed_iq']
        delta=views(a,b)
        data=delta if data is None else tuple(np.concatenate((v,w)) for v,w in zip(data,delta,strict=True))
        tick=perf_counter()
        bank=method.Detector.fit(known,enrolled,data,POSITION)
        path=out/f'osr-{n}.npz'
        bank.save(path)
        state=method.Detector.load(path,known,enrolled,data,POSITION)
        stats=dict(n=n,sid=sid,count=len(enrolled),detector_bytes=path.stat().st_size,
                   detector_fit_and_reload_s=perf_counter()-tick)
        states.append((state,stats))
        print('FROZEN',stats,flush=True)
    return states


def observations(root,d,ids):
    cap,_=original(root.parent)
    with np.load(cap/'query.npz',allow_pickle=False) as f:
        require(set(f)=={'iq','ids'},'Unexpected observed packet metadata')
        tokens,x=f['ids'],f['iq']
        require(len(set(tokens))==len(tokens)==len(x) and not set(tokens).intersection(ids)
                and np.isfinite(x).all() and x.shape[1:]==(2,256),'Bad observed packets')
    with np.load(d/'blind_views.npz',allow_pickle=False) as f:
        require(str(f['space'])==POSITION and np.array_equal(tokens,f['ids'])
                and all(k in ('space','ids') or k.startswith(('a_','b_')) for k in f),
                'Mismatched query features')
        a,b=({k[2:]:f[k] for k in f if k.startswith(prefix)} for prefix in ('a_','b_'))
    require(all(len(v)==len(tokens) for features in (a,b) for v in features.values()),
            'Misaligned query features')
    a['observed_iq']=b['observed_iq']=x
    return tokens,(a,b)


def replay(c,d,model,row,ids,features,views,method,out):
    n=row['n']
    with np.load(d/f'pred-{n}.npz',allow_pickle=False) as f:
        require(np.array_equal(ids,f['ids']) and tuple(f['names'])==model.names
                and tuple(f['support_ids'])==model.ids and str(f['sid'])==row['sid']
                and tuple(f['arms'])==reference.ARMS,'Mismatched blind proposals')
        p,a,proposal=f['pred'],f['anchor'],f['upstream']
        old=f['scores'][:,reference.ARMS.index(reference.PRIMARY)]
    scores=[]
    evidence=[]
    matched=method is budget_episode
    history=method.frozen_control(c,d.parents[1],model,ids) if matched else None
    def arguments(part):
        return dict(historical=history[part]) if history is not None else {}
    tick=perf_counter()
    for i in range(0,len(ids),96):
        part=slice(i,i+96)
        batch=views(*(take(v,part) for v in features))
        val,z=model.score(batch,proposal[part],old[part],space=POSITION,**arguments(part))
        if not i:
            t=perf_counter()
            single=model.score(tuple(v[:1] for v in batch),proposal[:1],old[:1],space=POSITION,
                               **arguments(slice(0,1)))
            row['B1_detector_s']=perf_counter()-t
            require(np.allclose(val[0],single[0][0],rtol=1.e-7,atol=1.e-7)
                    and np.allclose(z[0],single[1][0],rtol=1.e-7,atol=1.e-7),'Cross-packet coupling')
        scores.append(val)
        evidence.append(z)
    row['detector_s']=perf_counter()-tick
    scores=np.concatenate(scores)
    require(np.isfinite(scores).all() and scores.shape==(len(ids),len(method.ARMS)),
            'Membership output incomplete')
    with (out/f'pred-{n}.npz').open('xb') as stream:
        np.savez(stream,ids=ids,names=model.names,arms=method.ARMS,pred=p,anchor=a,scores=scores,
                 per_name=np.concatenate(evidence),support_ids=model.ids,sid=row['sid'])
    print('PREDICTED',n,len(ids),row['detector_s'],flush=True)


def run(path,config):
    c,rt,root=runtime(config)
    if path=='score':
        from .budget_score import score
        score(root,c,method(c).ARMS,method(c).PRIMARY)
        return
    require(path=='osr','Wrong replay path')
    d=reference_state(c,root)
    api=published(rt['project'],c,'scalr_pooled_run')
    device(c,rt,api)
    views=api.protected.views
    engine=method(c)
    out=root/path
    out.mkdir()
    states=enroll(c,root,d,views,engine,out)
    ids,features=observations(root,d,states[-1][0].ids)
    for bank,row in states:
        replay(c,d,bank,row,ids,features,views,engine,out)
    write(out/'complete.json',dict(run=c['run_id'],space=POSITION,arms=engine.ARMS,primary=engine.PRIMARY,
              packets=len(ids),stages=[row for _,row in states],upstream=panel(c)))
    print('ALL_PREDICTIONS_FROZEN',flush=True)


if __name__=='__main__':
    run(*sys.argv[1:])
