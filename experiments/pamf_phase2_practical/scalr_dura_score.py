"""Truth-side paired scoring after both receivers and both arms are frozen."""
from pathlib import Path
import numpy as np

from .io import read,write,require
from .episodic_score import metrics
from .scalr_shared_run import task_dir
from .scalr_shared_score import csv_file


def rates(y,p,n):
    m=metrics(y,p,6+n)
    return dict(count=len(y),correct=m['correct'],**{
        name:100*m[field] if m[field] is not None else None for name,field in
        [('old','old_macro_accuracy'),('new','new_macro_accuracy'),('H','H_macro'),
         ('f1','macro_f1'),('floor','class_floor'),('accuracy','accuracy')]})


def score(cfg,rt,root,*,capsule_root=None,full_route='S1Q1'):
    require(read(root/'predictions_complete.json')['status']=='ALL_PREDICTIONS_FIXED','Unfrozen predictions')
    out=root/'results'
    out.mkdir(exist_ok=False)
    rows,paired,slices,devices,costs=[],[],[],[],[]
    for u in cfg['units']:
        rx=u['rx']
        # The builder matched every observation ID and preserved the physical row order.
        truth=Path(rt['data_root'])/'score_only'/u['pool']/u['episode']/(rx+'.npz')
        with np.load(truth,allow_pickle=False) as a:
            labels,scenes,days=(a[k] for k in ('labels','scene_indices','days'))
        initial={}
        for n,sid in zip(cfg['sessions'],u['splits'],strict=True):
            spec=read(task_dir(capsule_root or root,'capsules',u)/'splits'/(sid+'.json'))
            pred={}
            for path in cfg['arms']:
                d=task_dir(root,path,u)
                done=read(d/'complete.json')
                cost,=[a for a in done['rows'] if a['n']==n]
                costs.append(dict(rx=rx,path=path,**cost,query_feature_s_shared=done['query_feature_s']))
                with np.load(d/f'pred-{n}.npz',allow_pickle=False) as a:
                    q=a['query_indices']
                    p=pred[path]=a['predicted_indices']
                    restricted=a['old_restricted_indices']
                y=labels[q]
                require(set(np.unique(y))==set(range(6+n)),'Missing device')
                r=rates(y,p,n)
                if not n:
                    initial[path]=r['old']
                old=y<6
                limited=rates(y[old],restricted[old],0)['old']
                group=dict(rx=rx,n=n,path=path)
                rows.append(dict(**group,**r,B=initial[path],loss=initial[path]-r['old'],
                                 internal=initial[path]-limited,displacement=limited-r['old']))
                for axis,values in [('scene',scenes[q]),('day',days[q])]:
                    for value in np.unique(values):
                        mask=values==value
                        slices.append(dict(**group,axis=axis,value=int(value),**rates(y[mask],p[mask],n)))
                for i,name in enumerate(spec['registered_classes']):
                    mask=y==i
                    devices.append(dict(**group,tx=name,count=int(mask.sum()),recall=100*float((p[mask]==i).mean())))
            a,b=pred['S0Q0'],pred[full_route]
            for role,mask in [('all',y>=0),('old',y<6),('new',y>=6)]:
                if mask.any():
                    wins=int(((a!=y)&(b==y)&mask).sum())
                    losses=int(((a==y)&(b!=y)&mask).sum())
                    paired.append(dict(rx=rx,n=n,role=role,count=int(mask.sum()),wins=wins,
                                       losses=losses,net=wins-losses,changed=int(((a!=b)&mask).sum())))
    summary=[]
    for n in cfg['sessions']:
        for path in cfg['arms']:
            block=[r for r in rows if r['n']==n and r['path']==path]
            require(len(block)==2,'Incomplete panel')
            summary.append(dict(n=n,path=path,**{k:(sum(x[k] for x in block) if k in ('correct','count')
                else float(np.mean([x[k] for x in block]))) for k in block[0]
                if k not in ('rx','n','path') and block[0][k] is not None}))
    for name,table in [('summary',summary),('units',rows),('paired',paired),('slices',slices),
                       ('devices',devices),('costs',costs)]:
        csv_file(out,name+'.csv',table)
    write(out/'verdict.json',dict(status='SCORED',rows=len(rows),alignment=cfg['alignment'],
                                  terminal_queries=sum(r['count'] for r in paired if r['n']==20 and r['role']=='all')))
