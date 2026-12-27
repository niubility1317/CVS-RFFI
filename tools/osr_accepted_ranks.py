"""Post-score order statistics inside R59 acceptance; no threshold or predictions exported."""
import csv
import sys
import numpy as np
from scipy.stats import rankdata

from experiments.osr.score import verify_predictions
from experiments.osr.witness_persistence import ARMS,branch
from experiments.pamf_phase2_practical.io import read
from experiments.pamf_phase2_practical.scalr_pilot import runtime


def auc(values,a,b):
    n,m=int(a.sum()),int(b.sum())
    if not n or not m:
        return ''
    ranks=rankdata(np.r_[values[a],values[b]])
    return (ranks[:n].sum()-n*(n+1)/2)/(n*m)


def main(config):
    cfg,_,root=runtime(config)
    assert cfg['verifier']=='witness_persistence' and read(root/'summary/status.json')['complete']
    ids,outputs=verify_predictions(root,cfg)
    truth=read(root.parent/cfg['reference_run']/'private/truth.json')
    by_id={v['id']:v for v in truth['queries']}
    assert len(ids)==len(by_id)==1728 and set(ids)==set(by_id)
    y,day=(np.array([by_id[i][key] for i in ids]) for key in ('y','day'))
    out=csv.writer(sys.stdout,lineterminator='\n')
    out.writerow(['path','n','subset','source','hit','miss','unknown','auc_correct','auc_incorrect',
                  'auc_known','auc_hit_vs_miss','auc_internal_hit','auc_internal_miss',
                  'budget','unknown_under_budget','miss_under_budget','unknown_zero_hit_loss'])
    for path in cfg['paths']:
        for n in cfg['stages']:
            pred,s=outputs[path,n]
            with np.load(root/'osr'/f'pred-{n}.npz',allow_pickle=False) as f:
                assert np.array_equal(ids,f['ids']) and f['arms'].tolist()==list(ARMS)
                h=f['evidence'].reshape(len(y),4,n)[:,1]
                w=f['witness']
            gap=branch.margins(h,w)
            active=s[:,3]>=0
            same=h.argmax(1)==y
            for label,idx in [('all',np.ones(len(y),bool))]+[(d,day==d) for d in np.unique(day)]:
                known=idx&active&(y<n)
                unknown=idx&active&(y>=26)
                hit,miss=known&(pred==y),known&(pred!=y)
                budget=int((idx&(y<n)).sum())//50
                for name,value in [('base',s[:,3]),('time',gap[:,0]),('pa',gap[:,1]),('cross',gap[:,2])]:
                    # Count correct acceptances no greater than each error. A tied score
                    # has to be removed in full to discard that error with a scalar cut.
                    ordered=np.sort(value[hit])
                    losses=np.searchsorted(ordered,value,side='right')
                    out.writerow([path,n,label,name,hit.sum(),miss.sum(),unknown.sum(),
                          auc(value,hit,unknown),auc(value,miss,unknown),auc(value,known,unknown),
                          auc(value,hit,miss),auc(value,known&same,unknown),auc(value,known&~same,unknown),
                          budget,(losses[unknown]<=budget).sum(),(losses[miss]<=budget).sum(),
                          (losses[unknown]==0).sum()])


if __name__=='__main__':
    main(sys.argv[1])
