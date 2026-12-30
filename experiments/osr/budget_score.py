"""Independent truth-last scoring of frozen continual open-set predictions."""
import sys
import numpy as np

from experiments.pamf_phase2_practical.io import read,write,require
from experiments.pamf_phase2_practical.scalr_pilot import runtime
from .budget_interface import check,original,POSITION,panel
from .budget_density import ARMS,PRIMARY
from .score import metrics,triage,development_p0,P0_SUBSETS


def verify(root,c,arms=ARMS,primary=PRIMARY):
    dest=root/'osr'
    done=read(dest/'complete.json')
    require(done['run']==c['run_id'] and done['arms']==list(arms) and done['primary']==primary
            and done['space']==POSITION and [r['sid'] for r in done['stages']]==c['splits']
            and [r['n'] for r in done['stages']]==c['stages'],'Incomplete upstream classification')
    cap,_=original(root.parent)
    with np.load(cap/'query.npz',allow_pickle=False) as f:
        ids=f['ids']
    require(len(set(ids))==len(ids)==done['packets']==1728,'Wrong physical query set')
    outputs={}
    known=[]
    accepted=[]
    expanded=[]
    for n,sid in zip(c['stages'],c['splits'],strict=True):
        with np.load(root.parent/panel(c)/'open_capsule'/(sid+'.npz'),allow_pickle=False) as f:
            known+=f['names'].tolist()
            accepted+=f['ids'].tolist()
        with np.load(dest/f'pred-{n}.npz',allow_pickle=False) as f:
            p,a,s=f['pred'],f['anchor'],f['scores']
            if c.get('osr_shots')==40:
                key=c['osr_splits'][c['stages'].index(n)]
                with np.load(root.parent/c['supplement_run']/'open_capsule'/(key+'.npz'),allow_pickle=False) as q:
                    require(str(q['split_id'])==key and str(q['capsule_id'])==c['osr_capsule'],
                            'Wrong verification budget')
                    expanded+=q['ids'].tolist()
                require(str(f['verifier_sid'])==key and f['verifier_ids'].tolist()==expanded
                        and len(expanded)==len(set(expanded))==40*n and not set(expanded).intersection(ids)
                        and np.array_equal(np.asarray(expanded).reshape(-1,40)[:,:20].ravel(),accepted),
                        'Invalid supplemental enrollment')
            require(str(f['sid'])==sid and f['arms'].tolist()==list(arms)
                    and f['names'].tolist()==known and f['support_ids'].tolist()==accepted
                    and len(accepted)==n*c['shots'] and np.array_equal(f['ids'],ids)
                    and s.shape==(len(ids),len(arms)) and np.isfinite(s).all()
                    and all(z.shape==(len(ids),) and np.all((z>=0)&(z<n)) for z in (p,a)),
                    'Missing, shifted or invalid predictions')
            outputs[n]=(p,a,s)
    return known,ids,outputs,done


def worst(items):
    if not items or any(row['auc'] is None for row in items):
        return None
    val=min(items,key=lambda row:row['auc'])
    return {k:val[k] for k in ('n','subset','auc','known','unknown')}


def score(root,c,arms=ARMS,primary=PRIMARY):
    check(c)
    names,ids,outputs,done=verify(root,c,arms,primary)
    truth=read(root.parent/c['reference_run']/'private/truth.json')
    idx={v['id']:v for v in truth['queries']}
    require(len(idx)==len(truth['queries'])==len(ids) and set(idx)==set(ids)
            and names==truth['roster'][:26],'Wrong truth-side alignment')
    y,day,scene=[np.array([idx[i][key] for i in ids]) for key in ('y','day','scene')]
    require(np.array_equal(np.bincount(y),np.full(36,48)) and set(scene)==set(P0_SUBSETS[1:])
            and set(day)=={'2021_03_15','2021_03_23'},'Missing identity, scene or date')
    subsets={'all':np.ones(len(y),bool)}
    for g in (day,scene):
        subsets.update({str(v):g==v for v in np.unique(g)})
    joint={d+'/'+s:(day==d)&(scene==s) for d in np.unique(day) for s in np.unique(scene)}
    main,cross,devices,conditional=[],[],[],[]
    last=0
    previous={}
    for n,(p,a,s) in outputs.items():
        for j,arm in enumerate(arms):
            pred=a if arm=='anchor_lr' else p
            v=s[:,j]
            accept=v>=0
            hit=pred==y
            same=dict(arm=arm,path='practical',n=n)
            conditional.append(dict(**same,**triage(y,n,pred,v)))
            for group,sub in ((main,subsets),(cross,joint)):
                for label,mask in sub.items():
                    r=metrics(y[mask],n,pred[mask],v[mask],truth['near'].get(str(n),[]),
                              last,previous.get((arm,label)),26)
                    if str(n) not in truth['near']:
                        r['near']=None
                        r['near_to_batch']=None
                    group.append(dict(**same,subset=label,**r))
                    previous[arm,label]=accept[mask],hit[mask]
            for i,tx in enumerate(truth['roster']):
                m=y==i
                role='old' if i<6 else 'history' if i<last else 'batch' if i<n else 'future' if i<26 else 'permanent'
                devices.append(dict(**same,tx=tx,role=role,count=int(m.sum()),
                                B=float(hit[m].mean()) if i<n else None,A=float((hit&accept)[m].mean()) if i<n else None,
                                C=float(accept[m].mean()),R=float((~accept)[m].mean()) if i>=n else None))
        last=n
    out=root/'summary'
    for key,rows in [('metrics',main),('dates_by_scene',cross),('devices',devices),('triage',conditional)]:
        write(out/(key+'.json'),rows)
    extremes={}
    for arm in arms:
        selected=[r for r in main if r['arm']==arm]
        extremes[arm]=dict(all=worst([r for r in selected if r['subset']=='all']),
            date=worst([r for r in selected if r['subset'].startswith('2021_')]),
            scene=worst([r for r in selected if r['subset'].startswith('practical_')]),
            joint=worst([r for r in cross if r['arm']==arm]))
    passed=development_p0(main,primary,c['paths'],c['stages'])
    ok=all(w is not None and w['auc']>.80 for w in extremes[primary].values())
    write(out/'status.json',dict(complete=True,development_only=True,primary=primary,
        P0_development=passed,strict_min_above_80=ok,minima=extremes,
        independent_confirmation=False,queries=len(ids),predictions=len(outputs),
        costs=done,capsule=c['capsule'],split_ids=c['splits'],arms=arms,
        classifier=c['classifier'],anchor=c['anchor'],near_missing=[8],classifier_shots=c['shots'],
        osr_shots=c.get('osr_shots',c['shots'])))
    print('SCORED',len(ids),len(main),len(cross),passed,ok,flush=True)


if __name__=='__main__':
    cfg,_,root=runtime(sys.argv[1])
    score(root,cfg)
