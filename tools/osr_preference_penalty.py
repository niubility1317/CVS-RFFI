"""Exact decomposition of the R65 to R66 margin change after scores are frozen."""
import csv
import sys
import numpy as np
from scipy.special import softmax, logsumexp
from scipy.stats import rankdata

from experiments.osr.cohort_preference import ARMS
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
    assert cfg['verifier']=='cohort_preference' and read(root/'summary/status.json')['complete']
    ids,outputs=verify_predictions(root,cfg)
    truth=read(root.parent/cfg['reference_run']/'private/truth.json')
    by_id={v['id']:v for v in truth['queries']}
    assert len(ids)==len(by_id)==1728 and set(ids)==set(by_id)
    y,day=(np.array([by_id[i][k] for i in ids]) for k in ('y','day'))
    out=csv.writer(sys.stdout,lineterminator='\n')
    out.writerow(['path','n','subset','group','records','alpha','self_penalty','interaction',
                  'profile_adjustment','total_shift','absolute_penalty','absolute_interaction',
                  'absolute_profile','self_positive','net_positive','self_auc','interaction_auc'])
    for n in cfg['stages']:
        with np.load(root/'osr'/f'pred-{n}.npz',allow_pickle=False) as f:
            assert np.array_equal(ids,f['ids']) and tuple(f['arms'])==ARMS
            h=f['evidence'].reshape(len(ids),4,n)[:,1]
            w=f['witness'][:,1]
        with np.load(root/'osr'/f'state-{n}.npz',allow_pickle=False) as f:
            b,_,_,_,scale=f[f'mix_{n}'][1]
        alpha=b*scale
        peaks=h==h.max(1,keepdims=True)
        row,j=np.nonzero(peaks)
        mask=np.arange(n)!=j[:,None]
        h0=h[row][mask].reshape(-1,n-1)
        z=scale*w[row][mask].reshape(-1,n-1)
        def reduce(v):
            return np.bincount(row,weights=v,minlength=len(ids))/peaks.sum(1)
        # K is the old tail value if all PA responses are identical.
        def lmean(x):
            return logsumexp(x,axis=1)-np.log(n-1)
        old_self=reduce(lmean((1.-alpha)*h0)-lmean(h0)-lmean(-alpha*h0))
        interaction=reduce(alignment(-alpha*h0,z))
        penalty=-old_self
        if alpha>=0:
            assert np.all(penalty>=-1e-10)
        else:
            assert np.all(penalty<=1e-10)
        for path in cfg['paths']:
            pred,s=outputs[path,n]
            adjustment=s[:,7]-s[:,6]
            delta=s[:,7]-s[:,5]
            np.testing.assert_allclose(penalty+interaction+adjustment,delta,atol=1e-10)
            for label,idx in [('all',np.ones(len(y),bool))]+[(d,day==d) for d in np.unique(day)]:
                base=idx&(s[:,3]>=0)
                added=idx&(s[:,7]>=0)&(s[:,5]<0)
                lost=idx&(s[:,7]<0)&(s[:,5]>=0)
                masks={'hit':pred==y,'miss':(pred!=y)&(y<n),'fixed':y>=26}
                for event,active in (('base',base),('added',added),('lost',lost)):
                    for group,kind in masks.items():
                        selected=active&kind
                        values=[penalty,interaction,adjustment,delta,abs(penalty),abs(interaction),
                                abs(adjustment),penalty>0,delta>0]
                        ref=base&masks['fixed']
                        out.writerow([path,n,label,event+'_'+group,int(selected.sum()),alpha,
                                      *[v[selected].mean() if selected.any() else '' for v in values],
                                      *[auc(v,selected,ref) if group!='fixed' else ''
                                        for v in (penalty,interaction)]])


if __name__=='__main__':
    main(sys.argv[1])
