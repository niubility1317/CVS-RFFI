"""Rank obligations at specified unknown rejection, for equal observation counts per TX."""
import csv
import sys

import numpy as np

from experiments.osr.score import methods, verify_predictions
from experiments.pamf_phase2_practical.io import read
from experiments.pamf_phase2_practical.scalr_pilot import runtime


def lower_bound(values,correct,negative,target=90):
    """Any known accepted at R>=target must outrank all but a fixed unknown quota."""
    m,k=len(negative),len(values)
    quota=(m*(100-target))//100
    need=(k*target+99)//100
    need_correct=max(0,int(correct.sum())-(2*k)//100)
    above=m-np.searchsorted(np.sort(negative),values,side='left')
    cost=np.maximum(above-quota,0)
    feasible=cost==0
    good=int((correct&feasible).sum())
    hits=np.sort(cost[correct])
    rest=np.sort(np.r_[hits[need_correct:],cost[~correct]])
    # Every feasible set must include need_correct correct nominations.
    # Choosing the cheapest mandatory hits and then the cheapest remainder is optimal.
    take=max(0,need-need_correct)
    total=int(hits[:need_correct].sum()+rest[:take].sum())
    lower=max(0,need-int(feasible.sum()),need_correct-good)
    assert int((hits[:need_correct]>0).sum()+(rest[:take]>0).sum())==lower
    return [k,m,quota,int(correct.sum()),int(feasible.sum()),good,need,need_correct,lower,total,
            total/(k*m),feasible.mean(),good/k,(correct.sum()-good)/k]


def main(config):
    cfg,_,root=runtime(config)
    assert cfg['verifier'] in ('cohort_offset','support_influence','pair_interaction') and read(root/'summary/status.json')['complete']
    arms,_=methods(cfg)
    ids,outputs=verify_predictions(root,cfg)
    truth=read(root.parent/cfg['reference_run']/'private/truth.json')
    index={v['id']:v for v in truth['queries']}
    assert len(ids)==len(index)==1728 and set(index)==set(ids)
    y,day=(np.array([index[i][k] for i in ids]) for k in ('y','day'))
    out=csv.writer(sys.stdout,lineterminator='\n')
    out.writerow(['path','n','subset','arm','target','known','unknown','quota','correct','possible',
                  'possible_correct','required','required_correct','known_changes','pair_changes',
                  'pair_fraction','ceiling_C','ceiling_A','minimum_loss'])
    for path in cfg['paths']:
        for n in cfg['stages']:
            pred,s=outputs[path,n]
            for label,idx in [('all',np.ones(len(y),bool))]+[(d,day==d) for d in np.unique(day)]:
                assert np.all(np.bincount(y[idx],minlength=36)==(48 if label=='all' else 24))
                known=(y<n)&idx
                unknown=(y>=n)&idx
                correct=pred[known]==y[known]
                for target in (90,95):
                    results=[lower_bound(v[known],correct,v[unknown],target) for v in s.T]
                    if 'support_offset' in arms:
                        assert results[arms.index('pa_tail')]==results[arms.index('support_offset')]
                    for arm,record in zip(arms,results,strict=True):
                        out.writerow([path,n,label,arm,target,*record])


if __name__=='__main__':
    main(sys.argv[1])
