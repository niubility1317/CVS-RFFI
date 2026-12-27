"""Score-only decomposition of two cues' identity agreement on the same records."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import softmax

from experiments.pamf_phase2_practical.io import read, require


def pieces(p,q,groups):
    """All expectations are empirical, with replacement, preserving record weights."""
    _,group=np.unique(groups,return_inverse=True)
    count=np.bincount(group)
    a=np.zeros((len(count),p.shape[1]))
    b=np.zeros_like(a)
    np.add.at(a,group,p)
    np.add.at(b,group,q)
    chance=1./p.shape[1]
    independent=p.mean(0)@q.mean(0)
    conditional=np.sum(a*b/count[:,None])/len(p)
    actual=np.einsum('ij,ij->',p,q)/len(p)
    parts=(independent-chance,conditional-independent,actual-conditional)
    require(abs(actual-chance-sum(parts))<1.e-10,'Invalid decomposition')
    return dict(records=len(p),devices=len(count),uniform=chance,independent=independent,
                same_device=conditional,observed=actual,marginal=parts[0],
                between_tx=parts[1],within_tx=parts[2])


def evaluate(cfg):
    runs=Path.cwd().parents[1]/'runs'
    truth=read(runs/cfg['reference_run']/'private/truth.json')
    ids=np.array([v['id'] for v in truth['queries']])
    y=np.array([v['y'] for v in truth['queries']])
    day=np.array([v['day'] for v in truth['queries']])
    rows=[]
    for number in (78,80):
        root=runs/('20261226-phase2-osr-continual-wisig-s2026092701-r'+str(number))
        st=read(root/'summary/status.json')
        require(st['complete'] and st['classifier_ref']==cfg['classifier_ref'],'Inconsistent classifier')
        for n in cfg['stages']:
            with np.load(root/'osr'/f'pred-{n}.npz') as f,np.load(root/'osr'/f'state-{n}.npz') as model:
                require(np.array_equal(f['ids'],ids) and f['names'].tolist()==truth['roster'][:n],
                        'Unmatched score rows or device order')
                h=f['evidence'][:,n:2*n]
                v=f['predictive'][:,2]*model[f'field_{n}'][2,2]
                p=softmax(h,axis=1)
                q=softmax(v,axis=1)
                overlap=n*(p*q).sum(1)
                s=f['score']
                require(np.allclose(s[:,7]-s[:,4],(overlap-1)/(overlap+1),atol=1e-9),'Wrong alignment')
            for label,m in [('known',y<n),('unknown',y>=n),('permanent',y>=26),
                            ('baseline_false',(y>=n)&(s[:,4]>=0))]:
                for subset in ['all',*np.unique(day)]:
                    ix=m if subset=='all' else m&(day==subset)
                    for mode in ('probability','winner'):
                        u,w=p[ix],q[ix]
                        if mode=='winner':
                            u,w=np.eye(n)[u.argmax(1)],np.eye(n)[w.argmax(1)]
                        extra={}
                        if subset=='all':
                            other=day[ix,None]!=day[None,ix]
                            same=y[ix,None]==y[None,ix]
                            pairs=other&same
                            require(pairs.any(),'Missing cross-date device pair')
                            # Ordered pairs, each pair weighted equally.
                            sim=u@w.T
                            extra=dict(days_same_tx=float(sim[pairs].mean()),days_other_tx=float(sim[other&~same].mean()),
                                       day_pairs=int(pairs.sum()),matched_devices=len(np.unique(y[ix][pairs.any(1)])))
                        else:
                            extra=dict(days_same_tx=None,days_other_tx=None,day_pairs=None,matched_devices=None)
                        rows.append(dict(version=number,n=n,group=label,day=subset,mode=mode,
                                         **pieces(u,w,y[ix]),**extra))
    return rows


if __name__=='__main__':
    print(json.dumps(evaluate(read(sys.argv[1])),allow_nan=False))
