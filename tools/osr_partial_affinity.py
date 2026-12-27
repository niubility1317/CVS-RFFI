"""Post-score decomposition of the identity agreement and group composition."""
import json
from pathlib import Path
import sys

import numpy as np

from experiments.osr.score import weights,ranking
from experiments.osr.partial_identity import peaks
from experiments.pamf_phase2_practical.io import read,require


def calculate(cfg):
    runs=Path.cwd().parents[1]/'runs'
    root=runs/cfg['run_id']
    require(read(root/'summary/status.json')['complete'],'Requires complete predictions')
    t=read(runs/cfg['reference_run']/'private/truth.json')
    ids=np.array([r['id'] for r in t['queries']])
    y=np.array([r['y'] for r in t['queries']])
    days=np.array([r['day'] for r in t['queries']])
    scenes=np.array([r['scene'] for r in t['queries']])
    groups={'all':np.ones(len(y),bool)}
    for values in (days,scenes):
        groups.update({str(v):values==v for v in np.unique(values)})
    out=[]
    last=0
    for n in cfg['stages']:
        with np.load(root/'osr'/f'pred-{n}.npz') as f, np.load(runs/cfg['classifier_ref']/'practical'/f'pred-{n}.npz') as c:
            require(np.array_equal(ids,f['ids']) and np.array_equal(ids,c['ids']),'Query order')
            z=f['predictive']
            hit=c['y']==y
            s=f['score']
        a,b=z.argmax(2).T
        win=z.mean(1).argmax(1)
        agree=a==b
        band,free,linked=peaks(z).T
        native=z[:,1].max(1)
        require((linked<=free+1e-12).all() and np.allclose(linked[agree],free[agree]),'Broken common peak')
        for label,mask in groups.items():
            k=mask&(y<n)
            u=mask&(y>=n)
            fixed=mask&(y>=26)
            batch=k&(y>=last)
            def mean(m,v):
                return float(weights(y,m)@v) if m.any() else None
            def auc(m,t,v):
                return ranking(v,weights(y,m),weights(y,t),hit)['auc']
            p=s[:,6]>=0
            q=s[:,7]>=0
            out.append(dict(n=n,group=label,known=int(k.sum()),unknown=int(u.sum()),
                       known_agree=mean(k,agree),unknown_agree=mean(u,agree),fixed_agree=mean(fixed,agree),
                       correct_agree=mean(k&hit,agree),wrong_agree=mean(k&~hit,agree),
                       band_id=mean(k,a==y),native_id=mean(k,b==y),joint_id=mean(k,win==y),
                       batch_id=mean(batch,win==y),known_penalty=mean(k,free-linked),
                       unknown_penalty=mean(u,free-linked),band_auc=auc(k,u,band),native_auc=auc(k,u,native),
                       free_auc=auc(k,u,free),linked_auc=auc(k,u,linked),agreement_auc=auc(k,u,linked-free),
                       batch_fixed_auc=auc(batch,fixed,linked),hit_fixed_auc=auc(k&hit,fixed,linked),
                       kept_unknown_same=int((u&agree&q).sum()),kept_unknown=int((u&q).sum()),
                       same_known_gain=int((k&hit&agree&q&~p).sum()),same_known_loss=int((k&hit&agree&~q&p).sum()),
                       same_unknown_gain=int((u&agree&~q&p).sum()),same_unknown_loss=int((u&agree&q&~p).sum())))
        last=n
    return out


if __name__=='__main__':
    print(json.dumps(calculate(read(sys.argv[1])),allow_nan=False))
