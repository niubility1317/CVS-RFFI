"""Evidence diagnostics for the two fixed activation windows and their joint maximum."""
from pathlib import Path
import json
import sys
import numpy as np
from scipy.stats import rankdata
from experiments.pamf_phase2_practical.io import read,require


def auc(a,b):
    return float((rankdata(np.r_[a,b])[:len(a)].mean()-(len(a)+1)/2)/len(b))


def evaluate(cfg):
    runs=Path.cwd().parents[1]/'runs'
    root=runs/cfg['run_id']
    require(read(root/'summary/status.json')['complete'],'Independent scores required')
    truth=read(runs/cfg['reference_run']/'private/truth.json')
    ids=np.array([v['id'] for v in truth['queries']])
    y=np.array([v['y'] for v in truth['queries']])
    masks={'all':np.ones(len(ids),bool)}
    for field in ('day','scene'):
        labels=np.array([v[field] for v in truth['queries']])
        masks.update({str(d):labels==d for d in np.unique(labels)})
    out=[]
    for n in cfg['stages']:
        with np.load(root/'osr'/f'pred-{n}.npz') as f, \
             np.load(runs/'20261226-phase2-osr-continual-wisig-s2026092701-r76'/'osr'/f'pred-{n}.npz') as old, \
             np.load(runs/cfg['classifier_ref']/'practical'/f'pred-{n}.npz') as head:
            require(all(np.array_equal(h['ids'],ids) and h['names'].tolist()==truth['roster'][:n]
                        for h in (f,old,head)),'Mismatched records')
            hit=head['y']==y
            s=f['score']
            require(np.array_equal(s[:,4]>=0,old['score'][:,4]>=0),'Mismatched baseline')
            origin=old['score'][:,7]>=0
            a,b=old['predictive'].argmax(2).T
            same=origin&(a==b)
            z=f['predictive']
            views=[old['predictive'].mean(1),z[:,0],z[:,1],z.mean(1)]
            accept=[origin,*(s[:,5:].T>=0)]
        for day,mask in masks.items():
            k=np.flatnonzero(mask&(y<n))
            u=np.flatnonzero(mask&(y>=n))
            h=np.flatnonzero(mask&hit)
            labels={'phase_anchor':('r76','magnitude','complex','paired'),
                    'local_activation':('r76','repeat','tail','paired')}[cfg['predictive_model']]
            for label,v,keep in zip(labels,views,accept,strict=True):
                win=v.argmax(1)
                m=v.max(1)
                out.append(dict(n=n,group=day,arm=label,
                    true_top=float(np.mean(win[k]==y[k])),held_auc=auc(v[k,y[k]],m[u]),
                    peak_auc=auc(m[k],m[u]),hit_auc=auc(m[h],m[u]),
                    shared_errors=int(same[u].sum()),shared_prevented=int((same[u]&~keep[u]).sum()),
                    shared_again=int((same[u]&(win[u]==a[u])).sum()),
                    prevented=int((origin[u]&~keep[u]).sum()),introduced=int((~origin[u]&keep[u]).sum()),
                    lost=int((origin[h]&~keep[h]).sum()),recovered=int((~origin[h]&keep[h]).sum())))
    return out


if __name__=='__main__':
    print(json.dumps(evaluate(read(sys.argv[1])),allow_nan=False))
