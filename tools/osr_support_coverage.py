"""Check distance-to-radius ratios on held supports and actual post-score probes."""
from pathlib import Path
import json
import sys
import numpy as np
from experiments.osr.named_radius import Membership,Neighborhood
from experiments.pamf_phase2_practical.io import read,require


def evaluate(cfg):
    runs=Path.cwd().parents[1]/'runs'
    root=runs/cfg['run_id']
    status=read(root/'summary/status.json')
    require(status['complete'] and status['primary']=='local_radius' and status['classifier_ref']==cfg['classifier_ref'],
            'Requires complete radius scoring')
    truth=read(runs/cfg['reference_run']/'private/truth.json')
    ids,y=[np.array([v[k] for v in truth['queries']]) for k in ('id','y')]
    out=[]
    for n,sid in zip(cfg['stages'],cfg['splits'],strict=True):
        model=Membership.load(root/'osr'/f'state-{n}.npz')
        K=model.gate.gram
        train=np.arange(n*5).reshape(n,5)
        held=[]
        for i in range(5):
            bank=np.delete(train,i,axis=1).ravel()
            test=train[:,i]
            g=Neighborhood(K[:,bank][:,:,bank],4)
            scores=g.scores(K[:,test][:,:,bank],K[:,test,test])
            held.append(scores[np.arange(n),:,np.arange(n)])
        with np.load(root/'osr'/f'pred-{n}.npz') as f:
            require(str(f['split'])==sid and f['names'].tolist()==truth['roster'][:n]
                    and np.array_equal(f['ids'],ids) and f['arms'][-1]=='local_radius','Wrong panel')
            z=f['predictive'][:,6:]
        populations={'held_support':np.concatenate(held),'known_true':z[y<n,:,y[y<n]],
                     'known_best':z[y<n].max(2),'unknown_best':z[y>=n].max(2)}
        for role,a in populations.items():
            for j,arm in enumerate(('shared_radius','local_radius')):
                v=a[:,j]
                require((v>-1).all() and (v<=1).all(),'Degenerate distance ratio')
                ratio=np.sqrt((1.-v)/(1.+v))
                q=np.quantile(ratio,[.1,.5,.9])
                out.append(dict(n=n,arm=arm,role=role,size=len(v),inside=int((v>=0.).sum()),
                                p10=float(q[0]),median=float(q[1]),p90=float(q[2])))
    return out


if __name__=='__main__':
    print(json.dumps(evaluate(read(sys.argv[1])),allow_nan=False))
