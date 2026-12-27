"""Post-score recurrence of a false template between two independent dates."""
import csv
import sys

import numpy as np
from scipy.stats import spearmanr

from experiments.osr.score import verify_predictions, methods
from experiments.pamf_phase2_practical.io import read
from experiments.pamf_phase2_practical.scalr_pilot import runtime


def recurrence(a,b):
    """Pair counts conditional on two accepted records; no threshold is estimated."""
    pa = a.sum(1)
    pb = b.sum(1)
    totals = np.outer(pa,pb)
    coincident = a@b.T
    same = np.trace(coincident)
    same_n = np.trace(totals)
    diff = coincident.sum()-same
    diff_n = totals.sum()-same_n
    if min(same_n,diff_n)<=0:
        raise ValueError('No paired observations')
    return (same,same_n,same/same_n,diff,diff_n,diff/diff_n)


def main(config):
    cfg,_,root=runtime(config)
    assert cfg['verifier'] in ('template_exposure','local_exposure') and read(root/'summary/status.json')['complete']
    ids,outputs=verify_predictions(root,cfg)
    arms,_=methods(cfg)
    truth=read(root.parent/cfg['reference_run']/'private/truth.json')
    rows={z['id']:z for z in truth['queries']}
    assert len(rows)==len(ids)==1728 and set(ids)==set(rows)
    y,day=(np.array([rows[i][field] for i in ids]) for field in ('y','day'))
    out=csv.writer(sys.stdout,lineterminator='\n')
    out.writerow(('n','arm','choice','first','second','same_hits','same_pairs','same_probability',
                  'other_hits','other_pairs','other_probability','same_min','same_max','other_min','other_max',
                  'day_rank','uniform_reference'))
    for n in cfg['stages']:
        ref,s=outputs['dura',n]
        raw=outputs['raw',n][0]
        with np.load(root/'osr'/f'pred-{n}.npz',allow_pickle=False) as f:
            assert np.array_equal(f['ids'],ids)
            h=f['evidence'].reshape(len(ids),4,n)
        for j in (1,3,5,7):
            live=(y>=26)&(s[:,j]>=0)
            for label,chosen in [('template',h[:,j//2].argmax(1)),('dura',ref),('raw',raw)]:
                counts=np.zeros((2,10,n),dtype=np.int64)
                for t,date in enumerate(np.unique(day)):
                    ii=live&(day==date)
                    np.add.at(counts[t],(y[ii]-26,chosen[ii]),1)
                assert counts.sum()==live.sum()
                loo=np.array([recurrence(*np.delete(counts,k,axis=1)) for k in range(10)])
                a,b=counts
                rho=spearmanr(a.sum(0),b.sum(0)).statistic
                out.writerow((n,arms[j],label,a.sum(),b.sum(),*recurrence(a,b),loo[:,2].min(),
                              loo[:,2].max(),loo[:,5].min(),loo[:,5].max(),rho,1/n))


if __name__=='__main__':
    main(sys.argv[1])
