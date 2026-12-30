"""Independent, truth-last accounting on natural and common query sets."""
from collections import defaultdict
from pathlib import Path

import numpy as np

from .episodic_score import metrics
from .io import read, write, require
from .milkr.scalr_shared_budget import SESSIONS
from .scalr_pooled_run import SINGLE, leaf, methods
from .scalr_shared_score import macro, transitions, csv_file
from .scalr_transfer_score import compare


def rates(y,p,size):
    m=metrics(y,p,size)
    return dict(count=len(y),correct=m['correct'],**{
        k:100*m[f] if m[f] is not None else None for k,f in
        [('old','old_macro_accuracy'),('new','new_macro_accuracy'),('H','H_macro'),
         ('f1','macro_f1'),('floor','class_floor'),('accuracy','accuracy')]})


def totals(records):
    groups=defaultdict(list)
    for r in records:
        groups[(r['panel'],r['k'],r['classes'],r['arm'])].append(r)
    for (panel,k,size,arm),group in groups.items():
        row=dict(panel=panel,k=k,classes=size,arm=arm,units=len(group))
        for key in ['count','correct','old','new','H','f1','floor','accuracy','batch','history',
                    'B','old_only','new_only','loss','internal','displacement']:
            v=[r[key] for r in group]
            row[key]=sum(v) if key in ('count','correct') else float(np.mean(v)) if v[0] is not None else None
        yield row


def score(cfg,rt,root):
    require(read(root/'predictions_complete.json')==dict(status='ALL_PREDICTIONS_FIXED',truth_read=False),
            'Only frozen prediction panels may be scored')
    if cfg.get('solver')=='protected_budget':
        budgets,stages=tuple(cfg['budgets']),SESSIONS
        options={k:methods(k,cfg) for k in budgets}
        target,direct='rank_paired','rank_direct'
    elif cfg.get('solver')=='anchored_rank':
        from .milkr.scalr_anchored_rank import ARMS
        budgets,stages,options=(10,),SESSIONS,{10:ARMS}
        target,direct='keep_paired','keep_direct'
    elif cfg.get('solver')=='balanced_slots':
        from .milkr.scalr_balanced_slots import ARMS
        budgets,stages,options=(10,),SESSIONS,{10:ARMS}
        target,direct='slot_paired','slot_direct'
    elif cfg.get('solver')=='joint_residual':
        from .milkr.scalr_joint_residual import ARMS
        budgets,stages,options=(10,),SESSIONS,{10:ARMS}
        target,direct='joint_paired','joint_direct'
    elif cfg.get('solver')=='arrival_budget':
        from .milkr.scalr_arrival_budget import ARMS
        budgets,stages,options=(10,),SESSIONS,{10:ARMS}
        target,direct='new_more','new_direct'
    elif cfg.get('solver') in ('arrival_only','class_holdout','response_rank'):
        from .scalr_arrival_run import MODES,STAGES
        cls,arms,_=MODES[cfg['solver']]
        budgets,stages,options=(5,),STAGES,{5:arms}
        target,direct=cls.primary,cls.direct_key
    else:
        one=cfg.get('solver') in SINGLE
        budgets=(1,) if one else (1,5,10,20)
        stages=SESSIONS
        options={k:methods(k,cfg) for k in budgets}
        target,direct=SINGLE[cfg['solver']][2:] if one else ('pooled','pooled_direct')
    single=len(budgets)==1
    out=root/'results'
    out.mkdir()
    tables={k:[] for k in ('units','devices','retained','pairs','slices','costs','coherence')}
    groups=defaultdict(dict)
    for u in cfg['units']:
        groups[u['pool'],u['episode'],u['rx']][u['k']]=u
    for (pool,episode,rx),bank in groups.items():
        require(set(bank)==set(budgets),'Missing budget')
        with np.load(Path(rt['data_root'])/'score_only'/pool/episode/(rx+'.npz'),allow_pickle=False) as z:
            labels,days,scenes=[z[k] for k in ('labels','days','scene_indices')]
        common={}
        for n in (() if single else stages):
            for k,u in bank.items():
                with np.load(leaf(root,u)/f'pred-{n}.npz',allow_pickle=False) as z:
                    ids=z['ids']
                    common[n]=np.intersect1d(common[n],ids) if n in common else ids
            require(len(np.unique(labels[common[n]]))==6+n, 'Missing class on common rows')
        for k,u in bank.items():
            folder=leaf(root,u)
            done=read(folder/'complete.json')
            starting,past={},{}
            cut=0
            for i,(row,n) in enumerate(zip(done['rows'],stages,strict=True)):
                size=n+6
                meta=dict(pool=pool,episode=episode,rx=rx,k=k,classes=size)
                tables['costs'].append(dict(meta,**row,peak_mib=done['peak_mib'],query_s=done['query_s']))
                with np.load(folder/f'pred-{n}.npz',allow_pickle=False) as z:
                    ids,names,rho=z['ids'],z['names'],z['coherence']
                    pred={arm:z[arm] for arm in options[k]}
                    old={arm:z['old_'+arm] for arm in options[k]}
                    new={arm:z['new_'+arm] for arm in options[k]} if n else {}
                y=labels[ids]
                require(np.array_equal(np.unique(y),np.arange(size)),'Unregistered class or missing queries')
                if n:
                    pos=np.full(len(labels),-1,int)
                    pos[ids]=np.arange(len(ids))
                    previous=pos[last]
                    require((previous>=0).all() and np.array_equal(np.sort(ids[y<cut]),np.sort(last)),
                            'Earlier physical queries changed')
                roles={'all':np.ones(len(y),bool),'old':y<6}
                if n:
                    roles.update(new=y>=6,batch=y>=cut)
                if cut>6:
                    roles['history']=(y>=6)&(y<cut)
                panels=[('natural',roles['all'])]
                if not single:
                    panels.append(('common',np.isin(ids,common[n])))
                for arm,p in pred.items():
                    tag=dict(meta,arm=arm)
                    for panel,mask in panels:
                        t,v=y[mask],p[mask]
                        r=rates(t,v,size)
                        if not n:
                            starting[panel,arm]=r['old']
                        base=starting[panel,arm]
                        inside=macro(t,old[arm][mask],range(6))
                        r.update(panel=panel,B=base,old_only=inside,
                                 new_only=macro(t,new[arm][mask],range(6,size)) if n else None,
                                 loss=base-r['old'],internal=base-inside,displacement=inside-r['old'],
                                 batch=macro(t,v,range(cut,size)) if n else None,
                                 history=macro(t,v,range(6,cut)) if cut>6 else None)
                        tables['units'].append(dict(tag,**r))
                    if n:
                        for group,mask in [('old',y[previous]<6),('history',y[previous]>=6)]:
                            if mask.any():
                                tables['retained'].append(dict(tag,group=group,
                                    **transitions(y[previous],p[previous],past[arm],mask,cut)))
                    for j,name in enumerate(names):
                        keep=y==j
                        tables['devices'].append(dict(tag,tx=name,count=int(keep.sum()),
                                                  recall=100*float((p[keep]==j).mean())))
                    for axis,values in [('day',days[ids]),('scene',scenes[ids])]:
                        for value in np.unique(values):
                            subset=values==value
                            tables['slices'].append(dict(tag,axis=axis,value=str(value),
                                **rates(y[subset],p[subset],size)))
                    for group,keep in roles.items():
                        tables['pairs'].append(dict(tag,group=group,**compare(y,p,pred[target],keep)))
                for idx,band in enumerate(('[0,.7)','[.7,.9)','[.9,.99)','[.99,1]')):
                    inside=np.digitize(rho,[.7,.9,.99])==idx
                    for role,mask in roles.items():
                        tables['coherence'].append(dict(meta,group=role,band=band,
                            **compare(y,pred[direct],pred[target],mask&inside)))
                cut,last,past=size,ids,pred
    tables['summary']=list(totals(tables['units']))
    expected=len(groups)*sum(len(options[k]) for k in budgets)*len(stages)
    require(len(tables['units'])==(1 if single else 2)*expected and len(tables['costs'])==len(cfg['units'])*len(stages),
            'Incomplete results')
    for name,records in tables.items():
        csv_file(out,name+'.csv',records)
    write(out/'verdict.json',dict(status='SCORED',rows=expected,common_rows=0 if single else expected,
          panels=len(groups),budgets=len(budgets),stages=len(stages),candidate=cfg['primary'],gate=cfg['gate']))
