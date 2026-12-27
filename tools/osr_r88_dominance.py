"""Necessary error counts of monotone fusion with matched R88 predictions. Score-side only."""
import json
from pathlib import Path
import sys
import numpy as np

from experiments.pamf_phase2_practical.io import read,require
from tools.osr_dominance import conflicts,certificates


def evaluate(cfg):
    runs=Path.cwd().parents[1]/'runs'
    root=runs/cfg['run_id']
    require(read(root/'summary/status.json')['complete'],'Need complete scores')
    truth=read(runs/cfg['reference_run']/'private/truth.json')
    ids=np.array([x['id'] for x in truth['queries']])
    y=np.array([x['y'] for x in truth['queries']])
    days=np.array([x['day'] for x in truth['queries']])
    out=[]
    for n,sid in zip(cfg['stages'],cfg['splits'],strict=True):
        def aligned(f):
            require(np.array_equal(f['ids'],ids) and str(f['split'])==sid and
                    f['names'].tolist()==truth['roster'][:n],'Inconsistent observations')
        with np.load(runs/cfg['classifier_ref']/'practical'/f'pred-{n}.npz') as h:
            aligned(h)
            require(str(h['arm'])=='neighbor','Wrong R88 method')
            pred=h['y']
        primary=[]
        all_scores=[]
        last=int(cfg['run_id'].rsplit('-r',1)[1])
        require(last in (77,78,79,80),'Unspecified family of verified margins')
        for number in (67,*range(70,last+1)):
            previous=runs/('20261226-phase2-osr-continual-wisig-s2026092701-r'+str(number))
            status=read(previous/'summary/status.json')
            require(status['complete'] and (number==67 or status['classifier_ref']==cfg['classifier_ref']),
                    'Missing complete compatible experiment')
            with np.load(previous/'osr'/f'pred-{n}.npz') as f:
                aligned(f)
                z=f['score']
                require(np.isfinite(z).all(),'Nonfinite margin')
                tag='exact_offset' if number==67 else status['primary']
                primary.append(z[:,list(f['arms']).index(tag)])
                all_scores.append(z)
                if number==76:
                    leader=f['predictive'].mean(1).argmax(1)
        for day in ('all',*np.unique(days)):
            m=days==day if day!='all' else np.ones(len(y),bool)
            require(len(np.unique(np.bincount(y[m])))==1,'Nonuniform TX counts')
            k=m&(y<n)
            u=m&(y>=n)
            hit=pred[k]==y[k]
            for name,z in [('primary',np.column_stack(primary)),('all',np.column_stack(all_scores))]:
                base=conflicts(z[k],z[u])
                for group,labels in [('global',None),('same_internal',leader),('same_r88',pred)]:
                    edges=base if labels is None else base&(labels[k,None]==labels[None,u])
                    count,hits,bound,a,b,c,flow=certificates(edges,hit)
                    quota=int(u.sum())//10
                    out.append(dict(n=n,day=str(day),family=name,group=group,columns=z.shape[1],
                        unique_scores=len(np.unique(z.T,axis=0)),known=int(k.sum()),unknown=int(u.sum()),
                        correct=int(hit.sum()),edges=int(edges.sum()),disjoint=count,correct_disjoint=hits,
                        known_errors_allowed=int(k.sum())//10,correct_losses_allowed=int(k.sum())//50,
                        false_accepted_allowed=quota,false_accepted_lower=int(bound),
                        cost_known=int(a),cost_loss=int(b),cost_unknown=int(c),integer_flow=int(flow),
                        positive_gap=int(max(0,bound-quota)),upper_R=float(1-bound/u.sum())))
    return out


if __name__=='__main__':
    print(json.dumps(evaluate(read(sys.argv[1])),allow_nan=False))
