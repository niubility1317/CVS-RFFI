"""Score-side component analysis for WiSig field projections and temporal similarity."""
import json
from pathlib import Path
import sys

import numpy as np
from experiments.osr.score import ranking,weights
from experiments.pamf_phase2_practical.io import read,require


def calculate(cfg):
    runs=Path.cwd().parents[1]/'runs'
    root=runs/cfg['run_id']
    require(read(root/'summary/status.json')['complete'],'Scores required')
    truth=read(runs/cfg['reference_run']/'private/truth.json')
    ids=np.array([q['id'] for q in truth['queries']])
    y=np.array([r['y'] for r in truth['queries']])
    days=np.array([r['day'] for r in truth['queries']])
    scenes=np.array([r['scene'] for r in truth['queries']])
    groups={'all':np.ones(len(ids),bool)}
    for labels in (days,scenes):
        groups.update({v:labels==v for v in np.unique(labels)})
    labels={'field_projector':('power','cross','full'),
            'temporal_gram':('time_gram','pa_gram','temporal_both')}[cfg['predictive_model']]
    rows=[]
    for n in cfg['stages']:
        with np.load(root/'osr'/f'pred-{n}.npz') as f, \
             np.load(runs/'20261226-phase2-osr-continual-wisig-s2026092701-r76'/'osr'/f'pred-{n}.npz') as before, \
             np.load(runs/cfg['classifier_ref']/'practical'/f'pred-{n}.npz') as head, \
             np.load(root/'osr'/f'state-{n}.npz') as d:
            require(all(np.array_equal(ids,q['ids']) for q in (before,f,head)),'Mismatched series')
            require(all(np.array_equal(q['names'],truth['roster'][:n]) for q in (f,before,head)),
                    'Changed registration order')
            require(f['arms'][-1] in ('field_full','temporal_both') and
                    np.array_equal(f['score'][:,4]>=0,before['score'][:,4]>=0),'Wrong family or R67 control')
            a,b=before['predictive'].argmax(2).T
            shared=(a==b)&(before['score'][:,7]>=0)
            z=f['predictive']
            score=f['score']
            h=f['evidence'][:,n:2*n]
            hit=head['y']==y
            rule=d[f'field_{n}']
        for j,arm in enumerate(labels):
            winner=(z[:,j]*rule[2,j]).argmax(1)
            shift=score[:,5+j]-score[:,4]
            accepted=score[:,5+j]>=0
            for label,mask in groups.items():
                k=mask&(y<n)
                u=mask&~k
                prior=shared&u
                def mean(m,v):
                    return float(weights(y,m)@v) if m.any() else None
                def auc(m,v):
                    return ranking(v,weights(y,m),weights(y,u),hit)['auc']
                rows.append(dict(n=n,group=str(label),arm=arm,positive=float(rule[0,j]),
                    negative=float(rule[1,j]),slope=float(rule[2,j]),
                    true_top=mean(k,y==winner),random=1./n,
                    agreement_known=mean(k,winner==h.argmax(1)),agreement_unknown=mean(u,winner==h.argmax(1)),
                    shift_auc=auc(k,shift),correct_auc=auc(k&hit,shift),
                    old_false=int(prior.sum()),still_false=int((prior&accepted).sum()),
                    protected=int((prior&~accepted).sum()),newly_false=int((u&~shared&accepted).sum()),
                    earlier_correct=int((k&shared&hit).sum()),lost_correct=int((k&shared&hit&~accepted).sum()),
                    agree_false=int((prior&(a==winner)).sum())))
    return rows


if __name__=='__main__':
    print(json.dumps(calculate(read(sys.argv[1])),allow_nan=False))
