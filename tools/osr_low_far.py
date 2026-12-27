"""Post-score mean acceptance and correct acceptance over FAR 0 to 10%, with linear ties."""
import json
import sys
from pathlib import Path

import numpy as np

from experiments.osr.score import weights,ranking
from experiments.pamf_phase2_practical.io import read,require


def areas(s,k,u,hit,limit):
    """Integrate the piecewise linear ROC / OSCR curves up to limit, then divide by limit."""
    order=np.argsort(-s,kind='stable')
    ends=np.r_[np.diff(s[order])!=0,True]
    def curve(w):
        return np.r_[0.,np.cumsum(w[order])[ends]]
    x=curve(u)
    width=np.diff(x)
    used=np.diff(np.minimum(x,limit))
    part=np.divide(used,width,out=np.zeros_like(used),where=width>0.)
    def area(w):
        y=curve(w)
        return float(used@(y[:-1]+.5*part*np.diff(y))/limit)
    return area(k),area(k*hit)


def evaluate(cfg):
    runs=Path.cwd().parents[1]/'runs'
    root=runs/cfg['run_id']
    status=read(root/'summary/status.json')
    require(status['complete'] and status['candidate_conditioned'],'Only after complete R88 scoring')
    truth=read(runs/cfg['reference_run']/'private/truth.json')
    ids,y,days,scenes=[np.array([q[key] for q in truth['queries']]) for key in ('id','y','day','scene')]
    groups={'all':np.ones(len(y),bool)}
    for values in (days,scenes):
        groups.update({str(v):values==v for v in np.unique(values)})
    out=[]
    for n,sid in zip(cfg['stages'],cfg['splits'],strict=True):
        with np.load(root/'osr'/f'pred-{n}.npz') as f, \
             np.load(runs/cfg['classifier_ref']/'practical'/f'pred-{n}.npz') as head:
            require(str(head['arm'])=='neighbor' and all(np.array_equal(g['ids'],ids)
                    and str(g['split'])==sid and g['names'].tolist()==truth['roster'][:n] for g in (head,f)),
                    'Unpaired R88 predictions')
            scores=f['score']
            arms=f['arms'].tolist()
            hit=head['y']==y
        require(np.isfinite(scores).all(),'Nonfinite prediction')
        for group,mask in groups.items():
            k,u=weights(y,mask&(y<n)),weights(y,mask&(y>=n))
            require(k.any() and u.any(),'Missing class group')
            for arm,s in zip(arms,scores.T,strict=True):
                full=ranking(s,k,u,hit)
                require(np.allclose(areas(s,k,u,hit,1.),[full['auc'],full['oscr']],rtol=1.e-10,atol=1.e-10),
                        'Mismatch with independent global integration')
                pc,pa=areas(s,k,u,hit,.1)
                out.append(dict(n=n,subset=group,arm=arm,auc=full['auc'],oscr=full['oscr'],
                                far_max=.1,mean_C=pc,mean_A=pa))
    return out


if __name__=='__main__':
    print(json.dumps(evaluate(read(sys.argv[1])),allow_nan=False))
