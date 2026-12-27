"""Post-score checks of template angles, held-out supports and repeated errors."""
from pathlib import Path
import json
import sys

import numpy as np
from scipy.stats import rankdata

from experiments.osr.angular_depth import Membership, responses, peaks
from experiments.pamf_phase2_practical.io import read, require


def auc(p,q):
    ranks=rankdata(np.r_[p,q])[:len(p)]
    return float((ranks.mean()-(len(p)+1)/2)/len(q))


def development(K,n):
    ix=np.arange(n*5).reshape(n,5)
    genuine,neg,pos=[],[],[]
    for f in range(5):
        q=ix[:,f]
        s=np.delete(ix,f,axis=1).ravel()
        z=responses(K[:,s][:,:,s],K[:,q][:,:,s],K[:,q,q],4)
        genuine.append(z[np.arange(n),:,np.arange(n)])
        for j in range(n):
            v=peaks(np.delete(z,j,axis=2))
            pos.append(np.delete(v,j,axis=0))
            neg.append(v[j])
    g=np.stack(genuine).mean(0)
    require(np.max(abs(g))<1e-6,'Inconsistent exchangeability check')
    return np.concatenate(pos),np.stack(neg)


def evaluate(cfg):
    runs=Path.cwd().parents[1]/'runs'
    root=runs/cfg['run_id']
    status=read(root/'summary/status.json')
    require(status['complete'] and status['primary']=='angular_joint','Final angular scores required')
    data=read(runs/cfg['reference_run']/'private/truth.json')
    ids=np.array([v['id'] for v in data['queries']])
    y=np.array([v['y'] for v in data['queries']])
    day=np.array([v['day'] for v in data['queries']])
    scene=np.array([v['scene'] for v in data['queries']])
    out=[]
    for n in cfg['stages']:
        model=Membership.load(root/'osr'/f'state-{n}.npz')
        pos,neg=development(model.gate.gram,n)
        with np.load(root/'osr'/f'pred-{n}.npz') as f, \
             np.load(runs/'20261226-phase2-osr-continual-wisig-s2026092701-r76'/'osr'/f'pred-{n}.npz') as prev, \
             np.load(runs/cfg['classifier_ref']/'practical'/f'pred-{n}.npz') as head:
            require(all(np.array_equal(h['ids'],ids) and h['names'].tolist()==data['roster'][:n]
                        for h in (f,prev,head)),'Unpaired predictions')
            hit=head['y']==y
            z=f['predictive']
            s=f['score']
            vals=peaks(z)
            a,b=prev['predictive'].argmax(2).T
            both=(a==b)&(prev['score'][:,7]>=0)
            require(np.array_equal(s[:,4]>=0,prev['score'][:,4]>=0),'Unmatched baseline')
        masks={'all':np.ones(len(y),bool)}
        for labels in (day,scene):
            masks.update({v:labels==v for v in np.unique(labels)})
        for label,m in masks.items():
            k=np.flatnonzero(m&(y<n))
            u=np.flatnonzero(m&(y>=n))
            shared=both&m&(y>=n)
            corr=both&m&hit
            for j,key in enumerate(('radial_joint','angular_free','angular_joint')):
                field=z[:,:2].mean(1) if j==0 else z[:,2:].mean(1)
                val=vals[:,j]
                transform=(lambda v:float(np.rad2deg(v.mean())+60.)) if j else (lambda v:float(v.mean()))
                own=field[k,y[k]]
                off=field[k].copy()
                off[np.arange(len(k)),y[k]]=-np.inf
                out.append(dict(n=n,group=str(label),arm=key,held_auc=auc(pos[:,j],neg[:,j]),
                    held_known=transform(pos[:,j]),held_unknown=transform(neg[:,j]),
                    query_known=transform(val[k]),query_unknown=transform(val[u]),
                    true_template=transform(own),other_best=transform(off.max(1)),
                    true_top=float(np.mean(field[k].argmax(1)==y[k])),
                    true_auc=auc(own,val[u]),query_auc=auc(val[k],val[u]),
                    winner_agreement=float(np.mean(z[u,2].argmax(1)==z[u,3].argmax(1))),
                    shared_false=int(shared.sum()),prevented=int((shared&(s[:,5+j]<0)).sum()),
                    shared_correct=int(corr.sum()),blocked=int((corr&(s[:,5+j]<0)).sum()),
                    known_below=int((own<0).sum()),known=len(k),
                    band_deg=float(60.+np.rad2deg(z[k,2,y[k]].mean())),
                    pamf_deg=float(60.+np.rad2deg(z[k,3,y[k]].mean()))))
    return out


if __name__=='__main__':
    print(json.dumps(evaluate(read(sys.argv[1])),allow_nan=False))
