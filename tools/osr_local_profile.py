"""Compare matched and permanent-unknown records within a frozen r47 winner."""
import csv
import sys

import numpy as np

from experiments.osr.score import verify_predictions,methods
from experiments.pamf_phase2_practical.io import read
from experiments.pamf_phase2_practical.scalr_pilot import runtime


def paired(x,y,keep):
    d=x[:,None]-y[None,:]
    # Subtraction of the same candidate correction introduces last-bit noise.
    return ((d>1e-12)+.5*(np.abs(d)<=1e-12))[keep].sum()


def main(config):
    cfg,_,root=runtime(config)
    assert cfg['verifier']=='local_exposure' and read(root/'summary/status.json')['complete']
    ids,outputs=verify_predictions(root,cfg)
    arms,primary=methods(cfg)
    truth=read(root.parent/cfg['reference_run']/'private/truth.json')
    rows={z['id']:z for z in truth['queries']}
    assert len(rows)==len(ids)==1728 and set(ids)==set(rows)
    y,date=(np.array([rows[i][field] for i in ids]) for field in ('y','day'))
    assert np.array_equal(np.bincount(y),np.full(36,48))
    out=csv.writer(sys.stdout,lineterminator='\n')
    out.writerow(('n','subset','active','genuine','impostor','pairs','auc_bias','auc_initial',
                  'auc_adjusted','auc_gate_old','auc_gate_new','min_drop','max_drop','changed_winner'))
    for n in cfg['stages']:
        _,scores=outputs['dura',n]
        with np.load(root/'osr'/f'pred-{n}.npz',allow_pickle=False) as f:
            assert np.array_equal(f['ids'],ids) and f['names'].tolist()==truth['roster'][:n]
            h=f['evidence'].reshape(len(ids),4,n)
        pre=h[:,1]
        win=pre.argmax(1)
        m=np.arange(len(y)),win
        control=h[:,2][m]
        after=h[:,3][m]
        delta=after-control
        for j in range(n):
            ii=win==j
            if ii.any():
                assert np.ptp((control-pre[m])[ii])<1e-10
        metrics=(delta,control,after,scores[:,arms.index('weighted_event')],scores[:,arms.index(primary)])
        for label,ii in [('all',np.ones(len(y),bool))]+[(str(d),date==d) for d in np.unique(date)]:
            a,b=np.flatnonzero(ii&(y==win)),np.flatnonzero(ii&(y>=26))
            same=win[a,None]==win[b]
            total=same.sum()
            values=[paired(x[a],x[b],same)/total for x in metrics]
            loo=[]
            for tx in range(26,36):
                split=same & (y[b]!=tx)
                loo.append(paired(delta[a],delta[b],split)/split.sum())
            out.writerow((n,label,len(set(win[a])&set(win[b])),len(a),len(b),total,*values,
                          min(loo),max(loo),int(((h[:,3].argmax(1)!=win)&ii).sum())))


if __name__=='__main__':
    main(sys.argv[1])
