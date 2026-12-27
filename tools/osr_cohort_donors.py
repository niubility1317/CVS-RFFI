"""Attribute frozen agreement by crossing packets within the same device and scene."""
import csv
import sys
import numpy as np
from scipy.special import softmax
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


def single_auc(matrix,weights,pos,neg):
    # Draw a single eligible response per anchor. Weight anchors equally even when
    # they have different donor pool sizes. Rank all possible independent pairs.
    def distribution(mask):
        anchor,donor=np.nonzero(weights[mask])
        v=matrix[mask][anchor,donor]
        z=weights[mask][anchor,donor]/mask.sum()
        assert abs(z.sum()-1)<1e-10
        return v,z
    a,u=distribution(pos)
    b,v=distribution(neg)
    order=np.argsort(b)
    ref=b[order]
    cdf=np.r_[0.,v[order].cumsum()]
    lo,hi=(np.searchsorted(ref,a,side=k) for k in ('left','right'))
    return u@((cdf[lo]+cdf[hi])*.5)


def main(config,single=False):
    cfg,_,root=runtime(config)
    assert cfg['verifier']=='identity_mixture' and read(root/'summary/status.json')['complete']
    ids,outputs=verify_predictions(root,cfg)
    truth=read(root.parent/cfg['reference_run']/'private/truth.json')
    by_id={v['id']:v for v in truth['queries']}
    assert len(ids)==len(by_id)==1728 and set(ids)==set(by_id)
    y,day=(np.array([by_id[i][k] for i in ids]) for k in ('y','day'))
    assert prior.PRIMARY=='residual_mix'
    out=csv.writer(sys.stdout,lineterminator='\n')
    scene=np.array([by_id[i]['scene'] for i in ids])
    # Complete counterfactual pools. Every donor relationship is fixed by truth-side
    # metadata, never by enrollment, decisions, or the magnitude of a score.
    same_device=y[:,None]==y
    same_date=day[:,None]==day
    same_scene=scene[:,None]==scene
    distinct=~np.eye(len(y),dtype=bool)
    cohorts=[same_device&same_date&distinct,same_device&~same_date,~same_device&same_date]
    assert all(np.all(v.sum(1)==k) for v,k in zip(cohorts,(23,24,840)))
    def pools(limit):
        masks=[v&limit for v in cohorts]
        valid=np.logical_and.reduce([v.any(1) for v in masks])
        return valid,[v[valid]/v[valid].sum(1,keepdims=True) for v in masks]
    panels={'all_scenes':pools(True),'matched_scene':pools(same_scene)}
    if single:
        out.writerow(['path','n','day','group','comparison','records','fixed','auc','single_auc','avg_auc'])
    else:
        out.writerow(['path','n','day','group','comparison','panel','records','fixed','auc',
                  'positive_mean','fixed_mean','paired_gain_known','paired_gain_fixed',
                  'known_pair_win','fixed_pair_win','gain_gap','drop_min','drop_max'])
    for n in cfg['stages']:
        if single and n!=26:
            continue
        with np.load(root/'osr'/f'pred-{n}.npz',allow_pickle=False) as f:
            assert np.array_equal(ids,f['ids']) and tuple(f['arms'])==prior.ARMS
            h=f['evidence'].reshape(len(ids),4,n)[:,1]
            w=f['witness'][:,1]
        with np.load(root/'osr'/f'state-{n}.npz',allow_pickle=False) as f:
            b,_,_,_,scale=f[f'mix_{n}'][1]
        p=softmax((1.-b*scale)*h,axis=1)
        q=softmax(scale*w,axis=1)
        observed=np.log(n*(p*q).sum(1))
        for panel,(valid,weights) in panels.items():
            if single and panel!='matched_scene':
                continue
            tests={'original':observed}
            if single:
                matrix=np.log(n*(p@q.T))
                np.testing.assert_allclose(matrix.diagonal(),observed,atol=1.e-12)
                all_others=(same_date & same_scene & distinct)[valid]
                weights=weights+[all_others/all_others.sum(1,keepdims=True)]
            for key,pool in zip(('same_day','other_day','other_device','all_other_packets'),weights):
                matched=pool@q
                values=np.full(len(y),np.nan)
                values[valid]=np.log(n*(p[valid]*matched).sum(1))
                tests[key]=values
            for path in cfg['paths']:
                pred,s=outputs[path,n]
                base=s[:,3]>=0
                for label,mask in [('all',np.ones(len(y),bool))]+[(d,day==d) for d in np.unique(day)]:
                    known=(y<n)&mask&valid
                    fixed=(y>=26)&mask&valid
                    for group,pos,neg in [('hit',base&known&(pred==y),base&fixed),
                                          ('miss',base&known&(pred!=y),base&fixed),
                                          ('all',known,fixed)]:
                        assert pos.any() and neg.any()
                        if single:
                            for (name,val),pool in zip(list(tests.items())[1:],weights,strict=True):
                                score=single_auc(matrix[valid],pool,pos[valid],neg[valid])
                                out.writerow([path,n,label,group,name,int(pos.sum()),int(neg.sum()),
                                              auc(observed,pos,neg),score,auc(val,pos,neg)])
                            continue
                        for name,val in tests.items():
                            jack=[auc(val,pos,neg&(y!=j)) for j in np.unique(y[neg])]
                            jack=[v for v in jack if v!='']
                            gap=observed-val
                            win=np.where(gap>0,1.,np.where(gap==0,.5,0.))
                            out.writerow([path,n,label,group,name,panel,int(pos.sum()),int(neg.sum()),
                                          auc(val,pos,neg),val[pos].mean(),val[neg].mean(),gap[pos].mean(),
                                          gap[neg].mean(),win[pos].mean(),win[neg].mean(),
                                          gap[pos].mean()-gap[neg].mean(),min(jack,default=''),max(jack,default='')])


if __name__=='__main__':
    main(sys.argv[1],single='--single' in sys.argv[2:])
