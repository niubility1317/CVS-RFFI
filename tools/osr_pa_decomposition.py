"""Paired post-score decomposition. Query labels are never used in registration."""
import csv
import sys
import numpy as np
from scipy.special import softmax, logsumexp
from scipy.stats import rankdata

from experiments.osr import identity_mixture as prior
from experiments.osr.score import verify_predictions
from experiments.pamf_phase2_practical.io import read
from experiments.pamf_phase2_practical.scalr_pilot import runtime


def auc(s,a,b):
    n,m=int(a.sum()),int(b.sum())
    if not n or not m:
        return ''
    return (rankdata(np.r_[s[a],s[b]])[:n].sum()-n*(n+1)/2)/(n*m)


def alignment(a,b):
    return np.log(a.shape[1]*(softmax(a,axis=1)*softmax(b,axis=1)).sum(1))


def main(config):
    cfg,_,root=runtime(config)
    assert cfg['verifier']=='identity_mixture' and read(root/'summary/status.json')['complete']
    ids,outputs=verify_predictions(root,cfg)
    truth=read(root.parent/cfg['reference_run']/'private/truth.json')
    by_id={v['id']:v for v in truth['queries']}
    assert len(ids)==len(by_id)==1728 and set(ids)==set(by_id)
    y,day=(np.array([by_id[i][k] for i in ids]) for k in ('y','day'))
    assert prior.PRIMARY=='residual_mix'
    out=csv.writer(sys.stdout,lineterminator='\n')
    out.writerow(['path','n','day','group','term','known','fixed','auc','known_mean',
                  'fixed_mean','known_std','fixed_std','pair_margin','drop_min','drop_max'])
    for n in cfg['stages']:
        with np.load(root/'osr'/f'pred-{n}.npz',allow_pickle=False) as f:
            assert np.array_equal(ids,f['ids']) and tuple(f['arms'])==prior.ARMS
            h=f['evidence'].reshape(len(ids),4,n)[:,1]
            w=f['witness'][:,1]
        with np.load(root/'osr'/f'state-{n}.npz',allow_pickle=False) as f:
            b,m1,m0,_,scale=f[f'mix_{n}'][1]
        # Randomize the PA response only, retaining the regression on h at its actual index.
        hh=(1.-b*scale)*h
        ww=scale*w
        center=-.5*(m1+m0)*scale
        pure_h=logsumexp(hh,axis=1)-logsumexp(h,axis=1)+center
        pure_w=logsumexp(ww,axis=1)-np.log(n)
        relation=alignment(hh,ww)
        total=pure_h+pure_w+relation
        parts=dict(mixture=total,match_only=pure_h,pa_level=pure_w,pa_alignment=relation,
                   unpaired=pure_h+pure_w,pa_total=pure_w+relation)
        for path in cfg['paths']:
            pred,s=outputs[path,n]
            np.testing.assert_allclose(s[:,7]-s[:,3],total,atol=1.e-10)
            base=s[:,3]>=0
            for label,idx in [('all',np.ones(len(y),bool))]+[(d,day==d) for d in np.unique(day)]:
                known=(y<n)&idx
                fixed=(y>=26)&idx
                for group,mask,neg in [('hit',base&known&(pred==y),base&fixed),
                                       ('miss',base&known&(pred!=y),base&fixed),
                                       ('all',known,fixed)]:
                    assert mask.any() and neg.any()
                    for term,value in parts.items():
                        diffs=[auc(value,mask,neg&(y!=uid)) for uid in np.unique(y[neg])]
                        diffs=[v for v in diffs if v!='']
                        pos,u=value[mask],value[neg]
                        out.writerow([path,n,label,group,term,len(pos),len(u),auc(value,mask,neg),
                                      pos.mean(),u.mean(),pos.std(),u.std(),pos.mean()-u.mean(),
                                      min(diffs,default=''),max(diffs,default='')])


if __name__=='__main__':
    main(sys.argv[1])
