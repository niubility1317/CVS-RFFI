"""Verify exact incremental half-distance updates and compare to the final named decision."""
import json
import sys
from pathlib import Path
import numpy as np

from experiments.osr.named_radius import Membership
from experiments.pamf_phase2_practical.io import read,require


def evaluate(cfg):
    runs=Path.cwd().parents[1]/'runs'
    root=runs/cfg['run_id']
    status=read(root/'summary/status.json')
    require(status['complete'] and status['classifier_ref']==cfg['classifier_ref']
            and status['primary']=='local_radius','Need scored radius candidate')
    truth=read(runs/cfg['reference_run']/'private/truth.json')
    ids,y=[np.array([v[k] for v in truth['queries']]) for k in ('id','y')]
    idx=np.arange(len(y))
    prev=0
    out=[]
    for n,sid in zip(cfg['stages'],cfg['splits'],strict=True):
        model=Membership.load(root/'osr'/f'state-{n}.npz')
        rad=model.gate.neighborhood.local
        with np.load(root/'osr'/f'pred-{n}.npz') as f, \
             np.load(runs/cfg['classifier_ref']/'practical'/f'pred-{n}.npz') as h:
            require(all(str(x['split'])==sid and np.array_equal(x['ids'],ids) and
                        x['names'].tolist()==truth['roster'][:n] for x in (f,h))
                    and str(h['arm'])=='neighbor' and f['arms'][-1]=='local_radius','Wrong panel')
            pred=h['y']
            yes=f['score'][:,-1]>=0
            local=f['predictive'][:,7]
            require(local.shape==(len(y),n) and np.isfinite(local).all(),'Missing radius responses')
        if prev:
            k=5*prev
            g=model.gate.gram.mean(0)
            cross=g.diagonal()[:k,None]+g.diagonal()[None,k:]-2.*g[:k,k:]
            expected=np.minimum(older,.25*np.maximum(cross,0.).min(1))
            require(np.allclose(expected,rad[:k],rtol=1.e-9,atol=1.e-9),'Bad incremental radius')
            delta=local[:,:prev]-prior
            require(delta.max()<=1.e-8,'Old raw inclusion score increased')
            fixed=pred==old_name
            changed=delta[idx,old_name]<-1.e-8
            for role,mask in [('permanent',y>=cfg['stages'][-1]),('new',(y>=prev)&(y<n)),
                              ('prior_correct',(y<prev)&(old_name==y)),('all',np.ones(len(y),bool))]:
                same=mask&fixed
                opened=same&yes&~old_yes
                closed=same&~yes&old_yes
                out.append(dict(prior=prev,n=n,role=role,old_points=k,shrunk_points=int((rad[:k]<older-1.e-9).sum()),
                    old_radius_median=float(np.median(np.sqrt(older))),
                    revised_radius_median=float(np.median(np.sqrt(rad[:k]))),
                    max_update_diff=float(np.max(abs(expected-rad[:k]))),
                    comparisons=int(delta[mask].size),raw_lower=int((delta[mask]<-1.e-8).sum()),
                    raw_higher=int((delta[mask]>1.e-8).sum()),same=int(same.sum()),
                    lower_same=int((same&changed).sum()),opened=int(opened.sum()),closed=int(closed.sum()),
                    opened_lower=int((opened&changed).sum()),closed_lower=int((closed&changed).sum()),
                    covered_before=int((prior[mask].max(1)>=0).sum()),covered_after=int((local[mask].max(1)>=0).sum())))
        prev,older,prior,old_name,old_yes=n,rad,local,pred,yes
    return out


if __name__=='__main__':
    print(json.dumps(evaluate(read(sys.argv[1])),allow_nan=False))
