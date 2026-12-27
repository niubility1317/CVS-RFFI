"""Paired post-score decomposition. Query labels are never used in registration."""
import csv
import sys
import numpy as np
from scipy.special import softmax
from scipy.stats import rankdata

from experiments.osr.support_influence import ARMS
from experiments.osr import cohort_agreement as prior, branch_correlation as branch
from experiments.osr.score import verify_predictions
from experiments.pamf_phase2_practical.io import read
from experiments.pamf_phase2_practical.scalr_pilot import runtime


def auc(s,a,b):
    n,m=int(a.sum()),int(b.sum())
    if not n or not m:
        return ''
    return (rankdata(np.r_[s[a],s[b]])[:n].sum()-n*(n+1)/2)/(n*m)


def main(config,decisions=False,matched=False,template=False):
    cfg,_,root=runtime(config)
    assert cfg['verifier']=='support_influence' and read(root/'summary/status.json')['complete']
    ids,outputs=verify_predictions(root,cfg)
    truth=read(root.parent/cfg['reference_run']/'private/truth.json')
    by_id={v['id']:v for v in truth['queries']}
    assert len(ids)==len(by_id)==1728 and set(ids)==set(by_id)
    y,day=(np.array([by_id[i][k] for i in ids]) for k in ('y','day'))
    prev=root.parent/cfg['agreement_ref']
    assert read(prev/'summary/status.json')['complete']
    out=csv.writer(sys.stdout,lineterminator='\n')
    if matched:
        out.writerow(['path','n','subset','group','match','records','negatives','pairs','covered_known',
                  'covered_unknown','auc_drop','auc_se','auc_jack','reject_gap','switch_gap',
                  'mean_peak_gap','mean_margin_gap','rho_se_peak','rho_se_margin'])
    elif decisions:
        out.writerow(['path','n','subset','arm','hit_auc','miss_auc','all_auc','hit_flip_gain','hit_flip_loss',
                      'miss_flip_gain','miss_flip_loss','fixed_flip_gain','fixed_flip_loss','all_gain','all_loss',
                      'added_right','removed_right','added_wrong','removed_wrong','added_fixed','removed_fixed',
                      'added_unknown','removed_unknown','gain_auc'])
    else:
        out.writerow(['path','n','subset','group','count','peak_match','peak_drop','peak_se','sd_margin',
                      'any_switch','any_reject','just_one_reject','all_five_reject','switch_only',
                      'reject_only','both','drop_rate','switch_rate','reject_rate','peak_drop_auc',
                      'peak_se_auc','score_sd_auc'])
    history=None
    start=0
    for n in cfg['stages']:
        with np.load(root/'osr'/f'pred-{n}.npz',allow_pickle=False) as f, \
                np.load(prev/'osr'/f'pred-{n}.npz',allow_pickle=False) as earlier:
            assert np.array_equal(ids,f['ids']) and tuple(f['arms'])==ARMS
            assert tuple(earlier['arms'])==prior.ARMS
            for key in ('ids','names','space','split','evidence','witness'):
                np.testing.assert_array_equal(f[key],earlier[key])
            h=f['evidence'].reshape(len(ids),4,n)[:,1]
            w=f['witness']
            effect=f['support_effects']
            control=earlier['score'][:,7]
            assert effect.shape==(len(ids),n,5)
        with np.load(root/'osr'/f'state-{n}.npz',allow_pickle=False) as state:
            params=[state['cuts'][-1,3],state[f'ref_{n}'],state[f'shift_{n}'][1],
                    state[f'limits_{n}'],state[f'wait_{n}']]
            rule=state[f'mix_{n}']
        def replay(panel):
            current=branch.step(panel,history,start,*params,w)
            score=current[:,3]+prior.increments(panel,w[:,1],rule)[:,3]
            return current,score
        current,anchor=replay(h)
        np.testing.assert_allclose(anchor,control,atol=1.e-9)
        ix=np.arange(len(ids))
        first=h.argmax(1)
        row=effect[ix,first]
        moved=[]
        margins=[]
        for pos in range(5):
            copy=h.copy()
            copy[ix,first]-=row[:,pos]
            moved.append(copy.argmax(1)!=first)
            margins.append(replay(copy)[1])
        history=current
        start=n
        margins=np.column_stack(margins)
        switched=np.column_stack(moved).any(1)
        negative=(margins<0).sum(1)
        rejected=negative>0
        worst=np.maximum(0.,effect.max(2))
        se=2*effect.std(2)
        p=softmax(h,axis=1)
        # Check via arithmetic probability mixtures, independent of log-sum-exp increments.
        absolute=np.log((p*np.exp(-worst)).sum(1))
        drop=np.log(n*(p*softmax(-worst,axis=1)).sum(1))
        jack=np.log(n*(p*softmax(-se,axis=1)).sum(1))
        delta=np.column_stack((absolute,drop,jack))
        for path in cfg['paths']:
            pred,s=outputs[path,n]
            np.testing.assert_allclose(s[:,4],control,atol=1e-10)
            np.testing.assert_array_equal(s[:,4]>=0,control>=0)
            np.testing.assert_allclose(s[:,5:],delta+control[:,None],atol=1e-9)
            base=control>=0
            for label,idx in [('all',np.ones(len(y),bool))]+[(d,day==d) for d in np.unique(day)]:
                known=(y<n)&idx
                fixed=(y>=26)&idx
                unknown=idx&~known
                right,wrong=known&(pred==y),known&(pred!=y)
                hit,miss,fa=base&right,base&wrong,base&fixed
                if matched:
                    # Cutpoints use only the baseline-accepted diagnostic set after scoring.
                    valid=hit|miss|fa
                    peak=h[ix,first]
                    gap=peak-np.partition(h,-2,axis=1)[:,-2]
                    def quartile(x):
                        return np.searchsorted(np.quantile(x[valid],[.25,.5,.75]),x)
                    bins={'all':np.zeros(len(y),int),'peak':quartile(peak),'margin':quartile(gap),
                          'both':4*quartile(peak)+quartile(gap)}
                    if template:
                        bins={'same_template':first,'same_peak':4*first+quartile(peak),
                              'same_margin':4*first+quartile(gap),'same_both':16*first+bins['both']}
                    def rho(a,b):
                        return np.corrcoef(rankdata(a[valid]),rankdata(b[valid]))[0,1]
                    uncertainty=se[ix,first]
                    rp,rm=rho(uncertainty,peak),rho(uncertainty,gap)
                    for group,mask in [('hit',hit),('miss',miss)]:
                        for tag,bucket in bins.items():
                            same=bucket[mask,None]==bucket[None,fa]
                            assert same.any()
                            def difference(v):
                                return (v[mask,None].astype(float)-v[None,fa].astype(float))[same]
                            def matched_auc(v):
                                return .5+.5*np.sign(difference(v)).mean()
                            out.writerow([path,n,label,group,tag,mask.sum(),fa.sum(),same.sum(),
                                          same.any(1).sum(),same.any(0).sum(),matched_auc(-worst[ix,first]),
                                          matched_auc(-uncertainty),matched_auc(jack),difference(rejected).mean(),
                                          difference(switched).mean(),difference(peak).mean(),difference(gap).mean(),
                                          rp,rm])
                    continue
                if decisions:
                    for k,name in enumerate(ARMS[5:]):
                        shift=delta[:,k]
                        now=s[:,k+5]
                        added=(now>=0)&~base
                        lost=(now<0)&base
                        flips=[]
                        for mask,opp in ((right,unknown),(wrong,unknown),(known,fixed),(known,unknown)):
                            before=np.sign(control[mask,None]-control[None,opp])
                            after=np.sign(now[mask,None]-now[None,opp])
                            flips.extend([int(((before<0)&(after>0)).sum()),int(((before>0)&(after<0)).sum())])
                        assert flips[0]+flips[2]==flips[6] and flips[1]+flips[3]==flips[7]
                        out.writerow([path,n,label,name,*[auc(shift,g,fa) for g in (hit,miss,hit|miss)],
                                      *flips,*[int((t&g).sum()) for g in (right,wrong,fixed,unknown)
                                               for t in (added,lost)],
                                      auc(now,known,unknown)-auc(control,known,unknown)])
                    continue
                for group,g in [('hit',hit),('miss',miss),('fixed',fa)]:
                    assert g.any() and fa.any()
                    flags=[switched,rejected,negative==1,negative==5,
                           switched&~rejected,rejected&~switched,switched&rejected]
                    count=[int((v&g).sum()) for v in flags]
                    assert count[0]==count[4]+count[6] and count[1]==count[5]+count[6]
                    stats=[worst[ix,first],se[ix,first],margins.std(1)]
                    out.writerow([path,n,label,group,int(g.sum()),int((g&(first==y)).sum()),
                                  *[q[g].mean() for q in stats],*count,(negative[g]/5).mean(),
                                  switched[g].mean(),rejected[g].mean(),
                                  *[auc(-q,g,fa) if group!='fixed' else '' for q in stats]])


if __name__=='__main__':
    main(sys.argv[1],decisions='--decisions' in sys.argv[2:],matched='--matched' in sys.argv[2:] or '--template' in sys.argv[2:],
         template='--template' in sys.argv[2:])
