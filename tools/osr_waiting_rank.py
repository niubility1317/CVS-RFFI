"""Frozen ranking diagnostics only in the precise recovery risk set."""
import csv
import sys

import numpy as np

from experiments.osr import admission
from experiments.osr.reciprocal_review import corroboration
from experiments.osr.score import verify_predictions
from experiments.pamf_phase2_practical.io import read
from experiments.pamf_phase2_practical.scalr_pilot import runtime


def auc(x,a,b):
    if not (a.any() and b.any()):
        return ''
    d=x[a,None]-x[b]
    return np.mean((d>0)+.5*(d==0))


def main(config):
    cfg,_,root=runtime(config)
    assert cfg['verifier']=='conditional_recovery' and read(root/'summary/status.json')['complete']
    ids,outputs=verify_predictions(root,cfg)
    truth=read(root.parent/cfg['reference_run']/'private/truth.json')
    by_id={v['id']:v for v in truth['queries']}
    assert len(ids)==len(by_id)==1728 and set(ids)==set(by_id)
    y,day=(np.array([by_id[i][key] for i in ids]) for key in ('y','day'))
    out=csv.writer(sys.stdout,lineterminator='\n')
    out.writerow(['path','n','subset','metric','hit','unknown','hit_tx','unknown_tx',
                  'auc','min_drop','max_drop','restored_unknown','tx_with_restored','largest_tx'])
    for path in cfg['paths']:
        for start,n in zip(cfg['stages'],cfg['stages'][1:]):
            pred,s=outputs[path,n]
            prev=outputs[path,start][1][:,7]>=0
            with np.load(root/'osr'/f'pred-{n}.npz',allow_pickle=False) as f:
                assert np.array_equal(ids,f['ids'])
                h=f['evidence'].reshape(len(y),4,n)[:,1]
            with np.load(root/'osr'/f'state-{n}.npz',allow_pickle=False) as f:
                z=corroboration(h,f[f'ref_{n}'],f[f'shift_{n}'][1])
                cut=f['cuts'][-1,3]
                u=f[f'wait_{n}'][0]
            tests,win,_=admission.values(h,h,start)
            entry=(win>=0)&((tests[:,1]>=cut[2,1])|(cut[2,5]==1))
            waiting=(s[:,2]>=0)&~prev&~entry&(win<=0)
            j=h.argmax(1)
            odds=admission.log_odds(h,j)
            signals=dict(aggregate=z,odds=odds,alignment=(z-odds)/np.sqrt(n-2),
                         peak=h.max(1),global_margin=s[:,2],old_margin=-win,
                         agreement=(pred==j).astype(float))
            for label,idx in [('all',np.ones(len(y),bool))]+[(d,day==d) for d in np.unique(day)]:
                hit=waiting&idx&(y==pred)
                unknown=waiting&idx&(y>=26)
                restored=unknown&(z>=u)
                bins=np.bincount(y[restored],minlength=36)
                for key,x in signals.items():
                    jack=[auc(x,hit,unknown&(y!=k)) for k in np.unique(y[unknown])]
                    jack=[v for v in jack if v!='']
                    out.writerow([path,n,label,key,hit.sum(),unknown.sum(),len(set(y[hit])),len(set(y[unknown])),
                                  auc(x,hit,unknown),min(jack,default=''),max(jack,default=''),
                                  restored.sum(),(bins>0).sum(),bins.max()])


if __name__=='__main__':
    main(sys.argv[1])
