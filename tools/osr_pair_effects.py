"""Paired post-score decomposition. Query labels are never used in registration."""
import csv
import sys
import numpy as np
from scipy.special import softmax
from scipy.stats import rankdata

from experiments.osr.pair_interaction import ARMS
from experiments.osr import cohort_agreement as prior, branch_correlation as branch
from experiments.osr.score import verify_predictions
from experiments.pamf_phase2_practical.io import read
from experiments.pamf_phase2_practical.scalr_pilot import runtime


def auc(s,a,b):
    n,m=int(a.sum()),int(b.sum())
    if not n or not m:
        return ''
    return (rankdata(np.r_[s[a],s[b]])[:n].sum()-n*(n+1)/2)/(n*m)


def main(config,view):
    cfg,_,root=runtime(config)
    assert cfg['verifier']=='pair_interaction' and read(root/'summary/status.json')['complete']
    ids,outputs=verify_predictions(root,cfg)
    truth=read(root.parent/cfg['reference_run']/'private/truth.json')
    by_id={v['id']:v for v in truth['queries']}
    assert len(ids)==len(by_id)==1728 and set(ids)==set(by_id)
    y,day=(np.array([by_id[i][k] for i in ids]) for k in ('y','day'))
    prev=root.parent/cfg['agreement_ref']
    assert read(prev/'summary/status.json')['complete']
    out=csv.writer(sys.stdout,lineterminator='\n')
    if view=='mass':
        out.writerow(['path','n','subset','group','count','global_pass','remaining_one',
                      'remaining_two','fixed_denominator','at_least_two','top_weight','effective',
                      'median_effective','pair_mean','pair_std','diagonal_mean','additive_off',
                      'peak_pair','enroll_pos_repeat','enroll_neg_repeat','ties'])
    elif view=='pairs':
        out.writerow(['path','n','subset','arm','group','matching','pairs','known','unknown',
                      'win','positive','negative','dominant_gain','dominant_loss'])
    else:
        assert view=='flips'
        out.writerow(['path','n','subset','arm','added_hit','removed_hit','added_miss','removed_miss',
                      'added_fixed','removed_fixed','added_unknown','removed_unknown',
                      'hit_gain','hit_loss','miss_gain','miss_loss','gain_auc','fixed_drop_min','fixed_drop_max'])
    for n in cfg['stages']:
        with np.load(root/'osr'/f'pred-{n}.npz',allow_pickle=False) as f, \
                np.load(prev/'osr'/f'pred-{n}.npz',allow_pickle=False) as ctrl:
            assert tuple(f['arms'])==ARMS and tuple(ctrl['arms'])==prior.ARMS
            for key in ('ids','names','space','split','evidence','witness'):
                np.testing.assert_array_equal(f[key],ctrl[key])
            np.testing.assert_array_equal(f['ids'],ids)
            h=f['evidence'].reshape(len(y),4,n)[:,1]
            anchor=ctrl['score'][:,7]
        with np.load(root/'osr'/f'state-{n}.npz',allow_pickle=False) as state:
            pos,neg=state[f'pair_{n}']
            cut=state['cuts'][-1,3,1,0]
        L=np.log((pos+n**-3)/(neg+n**-3))
        i,j=np.triu_indices(n,k=1)
        design=np.eye(n)[i]+np.eye(n)[j]
        b=np.linalg.lstsq(design,L[i,j],rcond=None)[0]
        residual=L-b[:,None]-b[None,:]
        np.fill_diagonal(residual,0.)
        np.testing.assert_allclose(residual.sum(1),0.,atol=1.e-10)
        p=softmax(h,axis=1)
        diag=(p**2)@L.diagonal()
        add=((p*(1-p))@(2*b))
        pair=2*((p[:,i]*p[:,j])@residual[i,j])
        values=np.stack([diag+add+pair,diag+add,pair],axis=1)
        rank=h.argsort(axis=1)[:,::-1]
        first,second=rank[:,:2].T
        top=h.max(1)
        gap=top-h[np.arange(len(y)),second]
        order=np.take_along_axis(h,rank,axis=1)
        passed=branch.transition.pool(h)>=cut
        skip1=branch.transition.pool(order[:,1:])>=cut
        skip2=branch.transition.pool(order[:,2:])>=cut
        same=branch.transition.pool(order[:,1:])+np.log((n-1)/n)>=cut
        assert np.all(~skip2|skip1) and np.all(~same|skip1)
        repeat=1./(p*p).sum(1)
        for path in cfg['paths']:
            pred,s=outputs[path,n]
            np.testing.assert_allclose(s[:,4],anchor,atol=1.e-10)
            np.testing.assert_allclose(s[:,5:],anchor[:,None]+values,atol=1.e-10)
            np.testing.assert_array_equal(s[:,2]>=0,passed)
            accept=anchor>=0
            for label,idx in [('all',np.ones(len(y),bool))]+[(d,day==d) for d in np.unique(day)]:
                known=(y<n)&idx
                fixed=(y>=26)&idx
                unknown=idx&~known
                right,wrong=known&(pred==y),known&(pred!=y)
                hit,miss,fa=accept&right,accept&wrong,accept&fixed
                valid=hit|miss|fa
                if view=='mass':
                    for group,g in [('hit',hit),('miss',miss),('fixed',fa)]:
                        flags=[passed,skip1,skip2,same,(h>=cut).sum(1)>=2]
                        out.writerow([path,n,label,group,g.sum(),*[int(v[g].sum()) for v in flags],
                                      p[g].max(1).mean(),repeat[g].mean(),np.median(repeat[g]),
                                      pair[g].mean(),pair[g].std(),diag[g].mean(),add[g].mean(),
                                      residual[first[g],second[g]].mean(),np.trace(pos),np.trace(neg),
                                      int((gap[g]==0).sum())])
                    continue
                def quartile(a):
                    return np.searchsorted(np.quantile(a[valid],[.25,.5,.75]),a)
                both=4*quartile(top)+quartile(gap)
                for k,name in enumerate(ARMS[5:]):
                    val=values[:,k]
                    now=s[:,5+k]
                    if view=='pairs':
                        for group,g in [('hit',hit),('miss',miss)]:
                            diff=val[g,None]-val[None,fa]
                            for tag,bucket in [('all',np.zeros(len(ids),int)),('same_top',first),
                                               ('margins',both),('both',first*16+both)]:
                                paired=bucket[g,None]==bucket[None,fa]
                                d=diff[paired]
                                assert d.size
                                out.writerow([path,n,label,name,group,tag,d.size,paired.any(1).sum(),
                                              paired.any(0).sum(),.5+.5*np.sign(d).mean(),
                                              val[g].mean(),val[fa].mean(),(d>0).sum(),(d<0).sum()])
                        continue
                    changed=[(now>=0)&~accept,(now<0)&accept]
                    outcomes=[int((t&g).sum()) for g in (right,wrong,fixed,unknown) for t in changed]
                    counts=[]
                    for g in (right,wrong):
                        a=anchor[g,None]-anchor[None,unknown]
                        z=now[g,None]-now[None,unknown]
                        counts.extend([int(((a<0)&(z>0)).sum()),int(((a>0)&(z<0)).sum())])
                    delta=auc(now,known,unknown)-auc(anchor,known,unknown)
                    jack=[auc(now,known,unknown&(y!=key))-auc(anchor,known,unknown&(y!=key))
                          for key in np.unique(y[fixed])]
                    out.writerow([path,n,label,name,*outcomes,*counts,delta,min(jack),max(jack)])


if __name__=='__main__':
    main(sys.argv[1],sys.argv[2])
