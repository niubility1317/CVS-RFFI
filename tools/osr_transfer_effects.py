"""Truth-side test of joint conditional evidence against R62 matched PA."""
import csv
import sys
import numpy as np
from scipy.stats import rankdata

from experiments.osr.transfer_strength import ARMS,increments
from experiments.osr import identity_mixture as prior
from experiments.osr.score import verify_predictions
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
    assert cfg['verifier']=='transfer_strength' and read(root/'summary/status.json')['complete']
    ids,outputs=verify_predictions(root,cfg)
    truth=read(root.parent/cfg['reference_run']/'private/truth.json')
    by_id={v['id']:v for v in truth['queries']}
    assert len(ids)==len(by_id)==1728 and set(ids)==set(by_id)
    y,day=(np.array([by_id[i][key] for i in ids]) for key in ('y','day'))
    out=csv.writer(sys.stdout,lineterminator='\n')
    prev=root.parent/cfg['mixture_ref']
    assert read(prev/'summary/status.json')['complete']
    out.writerow(['path','n','subset','arm','hit','miss','fixed','hit_auc','miss_auc','known_auc',
                  'internal_miss_auc','all_known_auc','removed_correct','added_correct','removed_wrong',
                  'added_wrong','removed_fixed','added_fixed','continuous_fixed','blocked_continuous',
                  'fit_strength','raw_cv_squared','transfer_strength','used_strength','cv_positive',
                  'cv_negative','cv_min','cv_max','drop_min','drop_max','target_hit','target_miss',
                  'target_fixed','auc_vs_r62','r62_gain','r62_loss','r62_fixed_removed','r62_fixed_added'])
    for path in cfg['paths']:
        continuous=np.ones(len(ids),bool)
        for n in cfg['stages']:
            pred,s=outputs[path,n]
            with np.load(root/'osr'/f'pred-{n}.npz',allow_pickle=False) as f, \
                    np.load(prev/'osr'/f'pred-{n}.npz',allow_pickle=False) as old:
                assert np.array_equal(ids,f['ids']) and f['arms'].tolist()==list(ARMS)
                assert tuple(old['arms'])==prior.ARMS
                for key in ('ids','names','space','split','evidence','witness'):
                    np.testing.assert_array_equal(f[key],old[key])
                h=f['evidence'].reshape(len(ids),4,n)[:,1]
                obs=f['witness']
                before=old['score']
                np.testing.assert_allclose(s[:,:4],before[:,:4],atol=1e-10)
                r62=before[:,7]
            with np.load(root/'osr'/f'state-{n}.npz',allow_pickle=False) as f:
                shift=increments(h,obs,f[f'coef_{n}'])
                sq=f[f'strength_{n}']
                held=f[f'folds_{n}']
            np.testing.assert_allclose(s[:,3:4]+shift,s[:,4:],atol=1e-9)
            np.testing.assert_allclose(sq[1],held.mean(0))
            used=np.sqrt([sq[2,0],sq[0,1],sq[0,0],sq[2,1]])
            base=s[:,3]>=0
            continuous&=base
            matched=h.argmax(1)==y
            for label,idx in [('all',np.ones(len(y),bool))]+[(d,day==d) for d in np.unique(day)]:
                known=(y<n)&idx
                fixed=(y>=26)&idx
                right,wrong=known&(pred==y),known&(pred!=y)
                hit,miss,unknown=base&right,base&wrong,base&fixed
                for k,arm in enumerate(ARMS[4:]):
                    j=int(k!=0)
                    fold=held[:,j]
                    value=shift[:,k]
                    current=s[:,4+k]>=0
                    removed=base&~current
                    added=~base&current
                    flip=[removed&right,added&right,removed&wrong,added&wrong,removed&fixed,added&fixed,
                          continuous&fixed,continuous&fixed&~current]
                    jack=[auc(value,miss,unknown&(y!=tx)) for tx in np.unique(y[unknown])]
                    jack=[v for v in jack if v!='']
                    delta=auc(s[:,4+k],known,idx&~known)-auc(r62,known,idx&~known)
                    acquired=current&(r62<0)
                    discarded=~current&(r62>=0)
                    against=[acquired&right,discarded&right,discarded&fixed,acquired&fixed]
                    out.writerow([path,n,label,arm,hit.sum(),miss.sum(),unknown.sum(),
                        auc(value,hit,unknown),auc(value,miss,unknown),auc(value,hit|miss,unknown),
                        auc(value,base&known&~matched,unknown),auc(value,known,fixed),
                        *[v.sum() for v in flip],np.sqrt(sq[0,j]),sq[1,j],np.sqrt(sq[2,j]),used[k],
                        (fold>0).sum(),(fold<0).sum(),fold.min(),fold.max(),min(jack,default=''),
                        max(jack,default=''),value[hit].mean(),value[miss].mean(),value[unknown].mean(),
                        delta,*[v.sum() for v in against]])


if __name__=='__main__':
    main(sys.argv[1])
