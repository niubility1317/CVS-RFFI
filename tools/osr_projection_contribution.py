"""Scoring only: contribution of each true device to a frozen PA reconstruction."""
import csv
import sys

import numpy as np
from scipy.optimize import nnls
from scipy.stats import rankdata

from experiments.osr.gallery_projection import RIDGE,projection
from experiments.osr.score import verify_predictions
from experiments.pamf_phase2_practical.io import read
from experiments.pamf_phase2_practical.scalr_pilot import runtime


def auc(x,group,unknown):
    n,m=int(group.sum()),int(unknown.sum())
    if not n or not m:
        return ''
    ranks=rankdata(np.r_[x[group],x[unknown]])
    return (ranks[:n].sum()-n*(n+1)/2)/(n*m)


def loss(gram,cross,full,labels):
    # The origin and every retained template stay frozen. No new gate is run.
    delta=np.zeros(len(labels))
    for j in range(len(gram)):
        rows=labels==j
        if not rows.any():
            continue
        keep=np.arange(len(gram))!=j
        reduced=projection(gram[keep][:,keep],cross[rows][:,keep])[:,3]
        delta[rows]=full[rows]-reduced
    assert delta.min()>-1e-8
    return np.maximum(0.,delta)


def main(config):
    cfg,_,root=runtime(config)
    assert cfg['verifier']=='gallery_projection' and read(root/'summary/status.json')['complete']
    ids,outputs=verify_predictions(root,cfg)
    truth=read(root.parent/cfg['reference_run']/'private/truth.json')
    by_id={v['id']:v for v in truth['queries']}
    assert len(ids)==len(by_id)==1728 and set(ids)==set(by_id)
    y=np.array([by_id[i]['y'] for i in ids])
    out=csv.writer(sys.stdout,lineterminator='\n')
    out.writerow(['path','n','subset','records','energy','energy_without_true','mean_delta',
                  'median_delta','true_unused','true_largest','mean_active','max_weight_share',
                  'largest_delta','auc_largest_delta','auc_active','auc_purity','unknown_records'])
    for n in cfg['stages']:
        with np.load(root/'osr'/f'pred-{n}.npz',allow_pickle=False) as f:
            assert np.array_equal(f['ids'],ids)
            cross=f['witness'][:,1]
            top=f['evidence'].reshape(len(ids),4,n)[:,1].argmax(1)
        with np.load(root/'osr'/f'state-{n}.npz',allow_pickle=False) as f:
            gram=f[f'gram_{n}']
        chol=np.linalg.cholesky(gram+np.eye(n)*RIDGE)
        coef=np.stack([nnls(chol.T,v,maxiter=10*n)[0] for v in np.linalg.solve(chol,cross.T).T])
        full=(coef*cross).sum(1)
        who=coef.argmax(1)
        active=(coef>1e-10).sum(1)
        share=coef.max(1)/np.maximum(coef.sum(1),1e-12)
        d=loss(gram,cross,full,y)
        key=loss(gram,cross,full,who)
        known=y<n
        unused=np.zeros(len(y),bool)
        unused[known]=coef[known,y[known]]<=1e-10
        assert np.all(d[unused]<1e-8)
        for path in cfg['paths']:
            pred,s=outputs[path,n]
            base=s[:,3]>=0
            for label,idx in [('known',known),('base_hit',base&(pred==y)),
                               ('base_miss',base&known&(pred!=y)),
                               ('base_internal_miss',base&known&(top!=y)),
                               ('fixed',y>=26),('base_fixed',base&(y>=26))]:
                unknown=(y>=26)&(base if label.startswith('base_') else True)
                is_known=not label.endswith('fixed')
                assert idx.any()
                stats=[(full-d)[idx].mean(),d[idx].mean(),np.median(d[idx]),unused[idx].sum(),
                       (who[idx]==y[idx]).sum()] if is_known else ['']*5
                ranks=[auc(v,idx,unknown) for v in (key,active,share)] if is_known else ['']*3
                out.writerow([path,n,label,idx.sum(),full[idx].mean(),*stats,active[idx].mean(),
                              share[idx].mean(),key[idx].mean(),*ranks,unknown.sum()])


if __name__=='__main__':
    main(sys.argv[1])
