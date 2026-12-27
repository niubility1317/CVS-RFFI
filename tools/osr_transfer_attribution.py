"""Attribution only: how much of the increment comes from the true device?"""
import csv
import sys
import numpy as np
from scipy.special import logsumexp,softmax
from scipy.stats import rankdata

from experiments.osr.score import verify_predictions
from experiments.osr.transfer_strength import ARMS
from experiments.pamf_phase2_practical.io import read
from experiments.pamf_phase2_practical.scalr_pilot import runtime


def auc(a,b):
    n,m=len(a),len(b)
    if not n or not m:
        return ''
    return (rankdata(np.r_[a,b])[:n].sum()-n*(n+1)/2)/(n*m)


def main(config,original=False):
    cfg,_,root=runtime(config)
    assert cfg['verifier']=='transfer_strength' and read(root/'summary/status.json')['complete']
    ids,outputs=verify_predictions(root,cfg)
    truth=read(root.parent/cfg['reference_run']/'private/truth.json')
    by_id={v['id']:v for v in truth['queries']}
    assert len(ids)==len(by_id)==1728 and set(ids)==set(by_id)
    y,day=(np.array([by_id[i][key] for i in ids]) for key in ('y','day'))
    out=csv.writer(sys.stdout,lineterminator='\n')
    out.writerow(['path','n','day','arm','group','records','fixed','true_llr','other_llr',
                  'positive_true_gap','true_weight','true_weight_after','true_top','true_top_after',
                  'mean_delta','mean_without_true','mean_true_effect','fixed_delta','delta_auc',
                  'without_true_auc','true_gap_h','true_gap_time','true_gap_pa','true_gap_cross'])
    for n in cfg['stages']:
        with np.load(root/'osr'/f'pred-{n}.npz',allow_pickle=False) as f:
            assert np.array_equal(f['ids'],ids) and tuple(f['arms'])==ARMS
            h=f['evidence'].reshape(len(y),4,n)[:,1]
            w=f['witness'].transpose(0,2,1)
        x=np.concatenate((h[:,:,None],w),axis=2)
        with np.load(root/'osr'/f'state-{n}.npz',allow_pickle=False) as f:
            coefficients=f[f'coef_{n}']
        arms=ARMS[4:]
        if original:
            from experiments.osr.identity_mixture import ARMS as predecessor
            source=root.parent/cfg['mixture_ref']/'osr'
            with np.load(source/f'state-{n}.npz',allow_pickle=False) as f:
                b,mu1,mu0,_,scale=f[f'mix_{n}'][1]
            coefficients=np.array([[-b,0.,1.,0.,-.5*(mu1+mu0)]])*scale
            with np.load(source/f'pred-{n}.npz',allow_pickle=False) as f:
                assert tuple(f['arms'])==predecessor and np.array_equal(ids,f['ids'])
                np.testing.assert_array_equal(f['evidence'].reshape(len(ids),4,n)[:,1],h)
                np.testing.assert_array_equal(f['witness'].transpose(0,2,1),w)
                original_scores=f['score']
            arms=('residual_mix',)
        ix=np.flatnonzero(y<n)
        target=ix,y[ix]
        others=h.copy()
        others[target]=-np.inf
        for j,arm in enumerate(arms):
            parts=x*coefficients[j,:4]
            terms=parts.sum(2)+coefficients[j,4]
            gap=(n*parts[target]-parts[ix].sum(1))/(n-1)
            true=terms[target]
            nontrue=(terms[ix].sum(1)-true)/(n-1)
            np.testing.assert_allclose(true-nontrue,gap.sum(1),atol=1e-9)
            delta=logsumexp(h+terms,axis=1)-logsumexp(h,axis=1)
            minus=logsumexp(others+terms,axis=1)-logsumexp(others,axis=1)
            weight=softmax(h,axis=1)[target]
            after=softmax(h+terms,axis=1)[target]
            top=h.argmax(1)[ix]==y[ix]
            new=(h+terms).argmax(1)[ix]==y[ix]
            for path in cfg['paths']:
                p,s=outputs[path,n]
                if original:
                    np.testing.assert_allclose(original_scores[:,:4],s[:,:4],atol=1e-10)
                    np.testing.assert_allclose(delta,original_scores[:,7]-s[:,3],atol=1e-9)
                else:
                    np.testing.assert_allclose(delta,s[:,4+j]-s[:,3],atol=1e-9)
                active=s[:,3]>=0
                for name,g in [('all',np.ones(len(ix),bool)),('hit',active[ix]&(p[ix]==y[ix])),
                               ('miss',active[ix]&(p[ix]!=y[ix])),('off',active[ix]&~top)]:
                    ref=(y>=26)&(True if name=='all' else active)
                    for label,mask in [('all',np.ones(len(y),bool))]+[(d,day==d) for d in np.unique(day)]:
                        select=g&mask[ix]
                        take=ix[select]
                        fixed=delta[ref&mask]
                        assert len(take) and len(fixed)
                        out.writerow([path,n,label,arm,name,len(take),len(fixed),true[select].mean(),
                            nontrue[select].mean(),(true[select]>nontrue[select]).sum(),weight[select].mean(),
                            after[select].mean(),top[select].sum(),new[select].sum(),delta[take].mean(),
                            minus[take].mean(),(delta[take]-minus[take]).mean(),fixed.mean(),
                            auc(delta[take],fixed),auc(minus[take],fixed),*gap[select].mean(0)])


if __name__=='__main__':
    main(sys.argv[1],original='--prior' in sys.argv[2:])
