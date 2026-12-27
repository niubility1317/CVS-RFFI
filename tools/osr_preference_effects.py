"""Paired post-score decomposition. Query labels are never used in registration."""
import csv
import sys
import numpy as np
from scipy.special import softmax
from scipy.stats import rankdata

from experiments.osr.cohort_preference import ARMS
from experiments.osr import cohort_agreement as prior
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


def main(config,transfer):
    cfg,_,root=runtime(config)
    assert cfg['verifier']=='cohort_preference' and read(root/'summary/status.json')['complete']
    ids,outputs=verify_predictions(root,cfg)
    truth=read(root.parent/cfg['reference_run']/'private/truth.json')
    by_id={v['id']:v for v in truth['queries']}
    assert len(ids)==len(by_id)==1728 and set(ids)==set(by_id)
    y,day=(np.array([by_id[i][k] for i in ids]) for k in ('y','day'))
    prev=root.parent/cfg['agreement_ref']
    assert read(prev/'summary/status.json')['complete']
    out=csv.writer(sys.stdout,lineterminator='\n')
    if transfer:
        out.writerow(['n','subset','omitted_tx_index','support_tv','actual_tv','residual_tv','cosine',
                      'mse_gain','log_gain'])
    else:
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
            baseline=old['score'][:,4]
        with np.load(root/'osr'/f'state-{n}.npz',allow_pickle=False) as f:
            b,m1,m0,_,scale=f[f'mix_{n}'][1]
            profile=f[f'preference_{n}']
        llr=(w-b*h-.5*(m1+m0))*scale
        total=np.log((softmax(h,axis=1)*np.exp(llr)).sum(1))
        peaks=h==h.max(1,keepdims=True)
        # Independent probability arithmetic for each possible excluded first choice.
        diag=np.zeros((len(ids),3))
        for j in range(n):
            rows=peaks[:,j]
            if not rows.any():
                continue
            x,z=np.delete(h[rows],j,axis=1),np.delete(w[rows],j,axis=1)
            diag[rows,0]+=alignment(x,np.delete(llr[rows],j,axis=1))
            p=softmax((1.-scale*b)*x,axis=1)
            q=softmax(scale*z,axis=1)
            numerator=(p*q).sum(1)
            diag[rows,1]+=np.log((n-1)*numerator)
            diag[rows,2]+=np.log(numerator/(p@np.delete(profile[j],j)))
        diag/=peaks.sum(1,keepdims=True)
        shifts=np.column_stack((total,diag+total[:,None]))
        isolated=np.column_stack((diag,diag[:,2]-diag[:,1]))
        if transfer:
            for label,idx in [('all',np.ones(len(y),bool))]+[(d,day==d) for d in np.unique(day)]:
                unknown=(y>=26)&idx
                # Each excluded template is scored against the same unseen set.
                # Control for device frequencies by averaging each device first.
                template=[]
                for device in np.unique(y[unknown]):
                    zz=scale*w[unknown&(y==device)]
                    template.append(np.stack([softmax(np.delete(zz,k,axis=1),axis=1).mean(0) for k in range(n)]))
                empirical=np.stack(template)
                d=profile[~np.eye(n,dtype=bool)].reshape(n,n-1)
                u=np.full_like(d,1./(n-1))
                tv=lambda x,y:np.abs(x-y).sum(1).mean()/2
                for omit in [-1,*range(len(empirical))]:
                    actual=empirical.mean(0) if omit<0 else np.delete(empirical,omit,axis=0).mean(0)
                    ratio=np.linalg.norm(actual-u)*np.linalg.norm(d-u)
                    cosine=((actual-u)*(d-u)).sum()/ratio if ratio>0 else ''
                    out.writerow([n,label,omit,tv(d,u),tv(actual,u),tv(actual,d),cosine,
                                  np.mean(((actual-u)**2-(actual-d)**2).sum(1)),
                                  np.mean((actual*np.log(d/u)).sum(1))])
            continue
        for path in cfg['paths']:
            pred,s=outputs[path,n]
            np.testing.assert_allclose(s[:,4],baseline,atol=1e-10)
            np.testing.assert_allclose(s[:,5],control,atol=1e-10)
            np.testing.assert_array_equal(s[:,4]>=0,baseline>=0)
            np.testing.assert_array_equal(s[:,5]>=0,control>=0)
            np.testing.assert_allclose(s[:,4:],s[:,3:4]+shifts,atol=1e-10)
            base=s[:,3]>=0
            for label,idx in [('all',np.ones(len(y),bool))]+[(d,day==d) for d in np.unique(day)]:
                known=(y<n)&idx
                fixed=(y>=26)&idx
                unknown=idx&~known
                right,wrong=known&(pred==y),known&(pred!=y)
                hit,miss,fa=base&right,base&wrong,base&fixed
                for k,arm in enumerate((*ARMS[4:],'T','U','V','bias_only')):
                    value=shifts[:,k] if k<4 else isolated[:,k-4]
                    # T, U, V and the profile correction have no standalone decision.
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
    main(sys.argv[1],transfer='--transfer' in sys.argv[2:])
