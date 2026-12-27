"""Truth-side test of identity-specific likelihood increments on the original R59 acceptance."""
import csv
import sys
import numpy as np
from scipy.stats import rankdata

from scipy.special import softmax
from experiments.osr import identity_mixture,crossed_strength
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
    assert cfg['verifier'] in ('identity_mixture','crossed_strength') and read(root/'summary/status.json')['complete']
    model=crossed_strength if cfg['verifier']=='crossed_strength' else identity_mixture
    ARMS=model.ARMS
    ids,outputs=verify_predictions(root,cfg)
    truth=read(root.parent/cfg['reference_run']/'private/truth.json')
    by_id={v['id']:v for v in truth['queries']}
    assert len(ids)==len(by_id)==1728 and set(ids)==set(by_id)
    y,day=(np.array([by_id[i][key] for i in ids]) for key in ('y','day'))
    out=csv.writer(sys.stdout,lineterminator='\n')
    out.writerow(['path','n','subset','arm','hit','miss','fixed','hit_auc','miss_auc','known_auc',
                  'internal_miss_auc','all_known_auc','removed_correct','added_correct','removed_wrong',
                  'added_wrong','removed_fixed','added_fixed','continuous_fixed','blocked_continuous',
                  'beta','fit_same','fit_diff','fit_sd','scale','target_hit','target_miss','target_fixed',
                  'negative_shift_known','negative_shift_fixed','miss_min','miss_max',
                  'true_weight_before','true_weight_after','non_top_weight_gain','known_changed',
                  'fixed_changed','delta_vs_top_miss','delta_vs_top_fixed','true_larger_than_other'])
    for path in cfg['paths']:
        continuous=np.ones(len(ids),bool)
        for n in cfg['stages']:
            pred,s=outputs[path,n]
            with np.load(root/'osr'/f'pred-{n}.npz',allow_pickle=False) as f:
                assert np.array_equal(ids,f['ids']) and f['arms'].tolist()==list(ARMS)
                h=f['evidence'].reshape(len(ids),4,n)[:,1]
                obs=f['witness'][:,1]
            with np.load(root/'osr'/f'state-{n}.npz',allow_pickle=False) as f:
                rule=f[f'mix_{n}']
            shift=model.increments(h,obs,rule)
            if model is crossed_strength:
                rule=model.exchange(rule)
            before=softmax(h,axis=1)
            winner=h.argmax(1)
            np.testing.assert_allclose(s[:,3:4]+shift,s[:,4:],atol=1e-9)
            base=s[:,3]>=0
            continuous&=base
            matched=h.argmax(1)==y
            for label,idx in [('all',np.ones(len(y),bool))]+[(d,day==d) for d in np.unique(day)]:
                known=(y<n)&idx
                fixed=(y>=26)&idx
                right,wrong=known&(pred==y),known&(pred!=y)
                hit,miss,unknown=base&right,base&wrong,base&fixed
                for k,arm in enumerate(ARMS[4:]):
                    beta,mu1,mu0,var,scale=rule[k//2]
                    llr=(obs-beta*h-.5*(mu1+mu0))*scale
                    after=softmax(h+llr,axis=1)
                    value=shift[:,k]
                    diff=value-shift[:,2*(k//2)]
                    target=llr[miss,y[miss]]
                    wrong_top=llr[miss,winner[miss]]
                    changed=after.argmax(1)!=winner
                    off=miss&(winner!=y)
                    wt0=before[off,y[off]]
                    wt1=after[off,y[off]]
                    current=s[:,4+k]>=0
                    removed=base&~current
                    added=~base&current
                    flip=[removed&right,added&right,removed&wrong,added&wrong,removed&fixed,added&fixed,
                          continuous&fixed,continuous&fixed&~current]
                    jack=[auc(value,miss,unknown&(y!=tx)) for tx in np.unique(y[unknown])]
                    jack=[v for v in jack if v!='']
                    out.writerow([path,n,label,arm,hit.sum(),miss.sum(),unknown.sum(),
                        auc(value,hit,unknown),auc(value,miss,unknown),auc(value,hit|miss,unknown),
                        auc(value,base&known&~matched,unknown),auc(value,known,fixed),
                        *[v.sum() for v in flip],beta,mu1,mu0,np.sqrt(var),scale,
                        value[hit].mean(),value[miss].mean(),value[unknown].mean(),
                        (value[known]<0).mean(),(value[fixed]<0).mean(),
                        min(jack,default=''),max(jack,default=''),wt0.mean() if len(wt0) else '',
                        wt1.mean() if len(wt1) else '',(wt1>wt0).sum(),
                        changed[known].sum(),changed[fixed].sum(),diff[miss].mean(),diff[unknown].mean(),
                        (target>wrong_top).sum()])


if __name__=='__main__':
    main(sys.argv[1])
