"""Paired post-score decomposition. Query labels are never used in registration."""
import csv
import sys
import numpy as np
from scipy.special import softmax
from scipy.stats import rankdata

from experiments.osr.cohort_offset import ARMS
from experiments.osr import cohort_preference as prior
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


def main(config,details=False):
    cfg,_,root=runtime(config)
    assert cfg['verifier']=='cohort_offset' and read(root/'summary/status.json')['complete']
    ids,outputs=verify_predictions(root,cfg)
    truth=read(root.parent/cfg['reference_run']/'private/truth.json')
    by_id={v['id']:v for v in truth['queries']}
    assert len(ids)==len(by_id)==1728 and set(ids)==set(by_id)
    y,day=(np.array([by_id[i][k] for i in ids]) for k in ('y','day'))
    prev=root.parent/cfg['preference_ref']
    assert read(prev/'summary/status.json')['complete']
    out=csv.writer(sys.stdout,lineterminator='\n')
    if details:
        out.writerow(['path','n','subset','group','count','estimate','actual','signed_error','mae','rmse',
                      'penalty_min','penalty_max','tx_min','tx_max','interaction','interaction_abs',
                      'support_minus_r65','exact_minus_r65','improved'])
    else:
        out.writerow(['path','n','subset','arm','control','known','fixed','right_plus','right_minus',
                      'wrong_plus','wrong_minus','fixed_plus','fixed_minus','unknown_plus','unknown_minus',
                      'auc_delta','delta_r','delta_a','delta_c','rank_flips','tie_changes'])
    for n in cfg['stages']:
        with np.load(root/'osr'/f'pred-{n}.npz',allow_pickle=False) as f, \
                np.load(prev/'osr'/f'pred-{n}.npz',allow_pickle=False) as old:
            assert np.array_equal(ids,f['ids']) and tuple(f['arms'])==ARMS
            assert tuple(old['arms'])==prior.ARMS
            for key in ('ids','names','space','split','evidence','witness'):
                np.testing.assert_array_equal(f[key],old[key])
            h=f['evidence'].reshape(len(ids),4,n)[:,1]
            w=f['witness'][:,1]
            controls=old['score'][:,[0,1,2,3,5,6]]
        with np.load(root/'osr'/f'state-{n}.npz',allow_pickle=False) as f:
            b,_,_,_,scale=f[f'mix_{n}'][1]
            estimated=f[f'offset_{n}']
        peaks=h==h.max(1,keepdims=True)
        row,top=np.nonzero(peaks)
        other=np.arange(n)!=top[:,None]
        x=h[row][other].reshape(-1,n-1)
        z=scale*w[row][other].reshape(-1,n-1)
        def combine(v):
            return np.bincount(row,weights=v,minlength=len(ids))/peaks.sum(1)
        actual=-combine(alignment(x,-scale*b*x))
        term=combine(alignment(-scale*b*x,z))
        center=estimated.mean()
        for path in cfg['paths']:
            pred,s=outputs[path,n]
            np.testing.assert_allclose(s[:,:6],controls,atol=1e-10)
            np.testing.assert_array_equal(s[:,:6]>=0,controls>=0)
            np.testing.assert_allclose(s[:,6],s[:,5]-actual,atol=1e-10)
            np.testing.assert_allclose(s[:,6]-s[:,4],term,atol=1e-10)
            np.testing.assert_allclose(s[:,7],s[:,5]-center,atol=1e-10)
            for label,idx in [('all',np.ones(len(y),bool))]+[(d,day==d) for d in np.unique(day)]:
                known=(y<n)&idx
                fixed=(y>=26)&idx
                unknown=idx&~known
                right,wrong=known&(pred==y),known&(pred!=y)
                if details:
                    for group,mask in [('hit',right),('miss',wrong),('fixed',fixed),('all',idx)]:
                        count=mask.sum()
                        assert count
                        a=actual[mask]
                        e=a-center
                        out.writerow([path,n,label,group,count,center,a.mean(),-e.mean(),
                                      abs(e).mean(),np.sqrt(np.square(e).mean()),a.min(),a.max(),
                                      estimated.min(),estimated.max(),term[mask].mean(),abs(term[mask]).mean(),
                                      (s[mask,7]-s[mask,4]).mean(),(s[mask,6]-s[mask,4]).mean(),
                                      (abs(e)<abs(a)).mean()])
                    continue
                for j,k in [(5,4),(6,4),(7,4),(6,5),(7,5),(7,6)]:
                    target,ref=s[:,j],s[:,k]
                    added=(target>=0)&(ref<0)
                    lost=(target<0)&(ref>=0)
                    counts=[int((a&g).sum()) for g in (right,wrong,fixed,unknown) for a in (added,lost)]
                    def order(v):
                        return np.sign(v[known,None]-v[None,unknown])
                    before,after=order(ref),order(target)
                    flips=int((before*after<0).sum())
                    ties=int(((before==0)!=(after==0)).sum())
                    diff=auc(target,known,unknown)-auc(ref,known,unknown)
                    assert abs(diff-(after-before).mean()*.5)<1.e-10
                    if j==7 and k==5:
                        assert not flips and not ties and abs(diff)<1.e-12
                    out.writerow([path,n,label,ARMS[j],ARMS[k],known.sum(),fixed.sum(),*counts,
                                  diff,(counts[7]-counts[6])/unknown.sum(),(counts[0]-counts[1])/known.sum(),
                                  (counts[0]+counts[2]-counts[1]-counts[3])/known.sum(),flips,ties])


if __name__=='__main__':
    main(sys.argv[1],details='--details' in sys.argv[2:])
