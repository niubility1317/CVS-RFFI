"""Paired post-score decomposition. Query labels are never used in registration."""
import csv
import sys
import numpy as np
from scipy.special import softmax
from scipy.stats import rankdata

from experiments.osr.cohort_agreement import ARMS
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
    assert cfg['verifier']=='cohort_agreement' and read(root/'summary/status.json')['complete']
    ids,outputs=verify_predictions(root,cfg)
    truth=read(root.parent/cfg['reference_run']/'private/truth.json')
    by_id={v['id']:v for v in truth['queries']}
    assert len(ids)==len(by_id)==1728 and set(ids)==set(by_id)
    y,day=(np.array([by_id[i][k] for i in ids]) for k in ('y','day'))
    prev=root.parent/cfg['mixture_ref']
    assert read(prev/'summary/status.json')['complete']
    out=csv.writer(sys.stdout,lineterminator='\n')
    out.writerow(['path','n','subset','arm','hit','miss','fixed','hit_auc','miss_auc','known_auc',
                  'miss_drop_min','miss_drop_max','hit_mean','miss_mean','fixed_mean','all_known_auc',
                  'auc_change','correct_gain','correct_loss','wrong_gain','wrong_loss','fixed_removed',
                  'fixed_added','all_removed','all_added','top_ties','std_shift'])
    for n in cfg['stages']:
        with np.load(root/'osr'/f'pred-{n}.npz',allow_pickle=False) as f, \
                np.load(prev/'osr'/f'pred-{n}.npz',allow_pickle=False) as old:
            assert np.array_equal(ids,f['ids']) and tuple(f['arms'])==ARMS
            assert tuple(old['arms'])==prior.ARMS
            for key in ('ids','names','space','split','evidence','witness'):
                np.testing.assert_array_equal(f[key],old[key])
            h=f['evidence'].reshape(len(ids),4,n)[:,1]
            w=f['witness'][:,1]
            control=old['score'][:,7]
        with np.load(root/'osr'/f'state-{n}.npz',allow_pickle=False) as f:
            b,m1,m0,_,scale=f[f'mix_{n}'][1]
        llr=(w-b*h-.5*(m1+m0))*scale
        common=np.log(np.exp(llr).mean(1))
        agreement=alignment(h,llr)
        peaks=h==h.max(1,keepdims=True)
        rest=np.zeros(len(ids))
        for j in range(n):
            rows=peaks[:,j]
            if rows.any():
                rest[rows]+=alignment(np.delete(h[rows],j,axis=1),np.delete(llr[rows],j,axis=1))
        rest/=peaks.sum(1)
        total=common+agreement
        shifts=np.column_stack((total,common,agreement,total+rest))
        for path in cfg['paths']:
            pred,s=outputs[path,n]
            np.testing.assert_allclose(s[:,4],control,atol=1e-10)
            np.testing.assert_array_equal(s[:,4]>=0,control>=0)
            np.testing.assert_allclose(s[:,4:],s[:,3:4]+shifts,atol=1e-10)
            base=s[:,3]>=0
            for label,idx in [('all',np.ones(len(y),bool))]+[(d,day==d) for d in np.unique(day)]:
                known=(y<n)&idx
                fixed=(y>=26)&idx
                unknown=idx&~known
                right,wrong=known&(pred==y),known&(pred!=y)
                hit,miss,fa=base&right,base&wrong,base&fixed
                for k,arm in enumerate((*ARMS[4:],'rest_only')):
                    value=shifts[:,k] if k<4 else rest
                    # rest_only denotes the increment diagnostic, never a new verdict.
                    flips=['']*9
                    if k<4:
                        accepted=s[:,4+k]>=0
                        gain=accepted&(control<0)
                        loss=~accepted&(control>=0)
                        events=(gain&right,loss&right,gain&wrong,loss&wrong,loss&fixed,gain&fixed,
                                loss&unknown,gain&unknown)
                        flips=[auc(s[:,4+k],known,unknown)-auc(control,known,unknown),
                               *[int(v.sum()) for v in events]]
                    jack=[auc(value,miss,fa&(y!=tx)) for tx in np.unique(y[fa])]
                    valid=[v for v in jack if v!='']
                    out.writerow([path,n,label,arm,*[int(v.sum()) for v in (hit,miss,fa)],
                                  *[auc(value,v,fa) for v in (hit,miss,hit|miss)],
                                  min(valid,default=''),max(valid,default=''),
                                  *[value[v].mean() if v.any() else '' for v in (hit,miss,fa)],
                                  auc(value,known,fixed),*flips,
                                  int((peaks[idx].sum(1)>1).sum()),value[idx].std()])


if __name__=='__main__':
    main(sys.argv[1])
