"""WiSig P01 support-only enrollment robustness. No target query or truth-side input.

Keep the six source columns fixed. Randomize the order of the twenty arrivals and
which one record of each identity is held out at a time, preserving physical IDs.
Each cache is private local development material. Export only aggregate reports.
"""
import argparse
import csv
from dataclasses import replace
from pathlib import Path

import numpy as np

from experiments.pamf_phase2_practical.milkr import (
    scalr_coherent as coherent, scalr_cohort as held, scalr_concord as cc,
    scalr_exchange as ex, scalr_periodic as periodic, scalr_renew as renew,
    scalr_rephase as core, scalr_subband as band,
)
from tools.scalr_label_permutation import load_support
from tools.scalr_pamf_branches import native_grams, reliability, mix


def folds(y,ids,seed,*,shots=4):
    indices=np.stack([val for _,val in band.wave.physical_folds(y,ids)],axis=1)
    if seed:
        rng=np.random.default_rng(seed)
        indices=np.stack([rng.permutation(row) for row in indices])
    if indices.shape[1]!=5 or shots not in (3,4):
        raise ValueError('Use exactly five eligible physical supports per class')
    for j,test in enumerate(indices.T):
        # The same item is held for scoring at K3 and K4. K3 also omits its cyclic neighbor.
        excluded=test if shots==4 else np.r_[test,indices[:,(j+1)%5]]
        train=np.setdiff1d(np.arange(len(y)),excluded)
        assert np.all(np.bincount(y[train])==shots)
        assert not set(ids[train]) & set(ids[test])
        yield train,test


def fit_episode(root,rx,seed,*,shots=4):
    features,ids,fixed=load_support(root,rx)
    iq=features.pop('observed_iq')
    first=features['teacher_probs'].shape[1]
    order=np.arange(len(ids)//5)
    if seed:
        order[first:]=np.random.default_rng(70000+seed).permutation(order[first:])
    ix=(5*order[:,None]+np.arange(5)).ravel()
    labels=np.arange(len(ix))//5
    data={'classes':order,'y':labels,'teacher':features['teacher_probs'][ix]}
    filled=np.zeros(len(labels),int)
    for tr,te in folds(labels,ids[ix],seed,shots=shots):
        filled[te]+=1
        def save(key,v):
            v=np.asarray(v)
            assert len(v)==len(te) and np.isfinite(v).all()
            data.setdefault(key,np.empty((len(ix),*v.shape[1:]),dtype=v.dtype))[te]=v
        chain,committees=[],[]
        test=held.subset(features,ix[te])
        signal=iq[ix[te]]
        x=band.wave.project(signal)
        w=None
        last=0
        for n in (first,first+5,first+10,len(order)):
            new=tr[(labels[tr]>=last)&(labels[tr]<n)]
            item=held.inner_step(held.subset(features,ix[new]),labels[new],ids[ix[new]],fixed,chain,shots=shots)
            assert len(item.y)==shots*n and set(item.ids).isdisjoint(ids[ix[te]])
            chain.append(item)
            committees.append(band.parent.votes.Committee.fit(item) if last else None)
            w=band.wave.Wave.append(item,iq[ix[new]],w)
            model=coherent.Bank.fit(replace(item,path='S0Q0'),w)
            cross=model.kernel(x,w.support)
            local,_=model.evidence(cross)
            g=band.gram(w.support,w.support)
            op=periodic.Mapping.fit(w.support,g[0],item.y)
            ph,joint=op.scores(x,cross[0])
            wave=w.evaluate(signal)[2]
            choices,_,point,_=band.parent.votes.infer(chain,committees,test)
            fused=wave+.5*point
            if not last:
                base=2.5*choices['resample']+fused+.5*local
                save('base',base+ph.mean(0)+joint)
                save('prior',base.argmax(1))
                last=n
                continue
            extra=model.spectral.evaluate(signal)[0]
            updated=.25*band.wave.fuse(choices['resample'],wave,True)+.75*fused+.5*extra.mean(0)+1.5*local
            a,b=[],[]
            for mask,mode in [(item.y<n,'joint'),(item.y<first,'old')]:
                change=core.Adaptation.fit(w.support,item.y,g[0],mask,mode)
                a.append(ex.auxiliary(change,w.support,g[0],training=True))
                c,_,score=ex.auxiliary(change,x,cross[0])
                b.append(c)
                save(mode+str(n),score)
            pa,pb=native_grams(item.features,test)
            _,weights=reliability(pa,item.y)
            ga,gb=mix(pa,pb,weights)
            ua=cc.context_kernel(item.features,item.features,w.support,w.support,g)
            ub=cc.context_kernel(test,item.features,x,w.support,cross[:2])
            sa=g.mean(0)+band.wave.kernels(w.support,w.support).mean(0)
            sb=cross[:2].mean(0)+band.wave.kernels(x,w.support).mean(0)
            ma,mb=np.mean(a,axis=0),np.mean(b,axis=0)
            def dist(G,Q):
                return ex.Geometry.fit(G,item.y,embedding_weight=2.).distances(Q)
            four=dist((ma+ua)/4,(mb+ub)/4)
            raw=dist((ma+sa)/3,(mb+sb)/3)
            pamf=dist(ga,gb)
            for name,v in [('z',updated),('local',point),('drift',ph.mean(0)),('map',joint),
                           ('white',four[1]),('four',four[-1]),('raw',raw[-1]),('pamf',pamf[-1])]:
                save(name+str(n),v)
            last=n
    assert (filled==1).all()
    return data


def build(root,folder,rx,count,first=0,*,shots=4):
    folder.mkdir(exist_ok=True,parents=True)
    for j in range(first,first+count):
        prefix='k3_' if shots==3 else ''
        dest=folder/f'{prefix}{rx}_{j:03d}.npz'
        with dest.open('xb') as f:
            np.savez(f,**fit_episode(root,rx,j,shots=shots))
        print(dest.name,flush=True)


def decisions(d,name):
    """Replay a single causal chain on physical hold-outs, without any query files."""
    base=out=d['base']
    yield out
    for n in (11,16,26):
        get=lambda k:d[k+str(n)]
        args=(out,base,d['prior'],get('z'),get('local'),get('drift')[None],
              get('map'),d['teacher'],get('joint'))
        geometry=(None,get('white'),None,get('four'))
        if name=='rephase':
            out=core.advance(*args,correct_old=True)
        elif name in ('neighbor','neighbor_gate','neighbor_rank','neighbor_free','neighbor_static',
                      'revisit','revisit_current','revisit_history','revisit_direct','revisit_broad'):
            k=out.shape[1]
            z=get('emb')
            out=renew.advance(*args,get('old'),geometry,get('pamf'),'align',response=(z,get('simplex')))
            local=get('conditional_old' if name=='neighbor_static' else 'conditional_joint')
            renew.near.update(out,k,base.shape[1],.5*(get('joint')+get('old')),get('z')+get('drift')+get('map'),
                              get('pamf'),z,(get('physical'),get('matched'),local),'neighbor' if name in renew.revisit.NAMES else name)
            if name in renew.revisit.NAMES:
                parts=[(get('tight_'+key),get('wide_'+key)) for key in ('joint','old')]
                renew.revisit.update(out,k,base.shape[1],get('old'),parts,name)
        elif name=='concord':
            out=cc.advance(*args,get('old'),geometry,name)
        else:
            response=(get('emb'),get('simplex')) if name in renew.ALIGN else d.get('contrast'+str(n))
            out=renew.advance(*args,get('old'),geometry,get('pamf'),name,response=response)
        yield out


def results(folder,count,accord=False):
    names=('rephase','concord','renew_old','renew_rank','renew_gate','renew_off','renew')
    if accord:
        names=('rephase','concord','renew','accord_guard','accord_new','accord_pair','accord_off','accord')
    for rx in ('1-1','14-7'):
        for j in range(count):
            with np.load(folder/f'{rx}_{j:03d}.npz',allow_pickle=False) as state:
                d=dict(state)
            y=d['y']
            target=d['classes'][y]
            ref=list(decisions(d,'renew' if accord else 'concord'))
            for name in names:
                previous=None
                for scores,baseline in zip(decisions(d,name),ref,strict=True):
                    n=scores.shape[1]
                    seen=y<n
                    assert baseline.shape==scores.shape
                    good=scores.argmax(1)==y
                    if previous is not None:
                        diff=good.astype(int)-(baseline.argmax(1)==y)
                        cut=previous.shape[1]
                        prev=previous.argmax(1)==y
                        for cohort,group in [('old',y<6),('earlier',(y>=6)&(y<cut)),('arriving',(y>=cut)&seen)]:
                            if not group.any():
                                continue
                            changes=np.bincount(target[group],weights=diff[group],minlength=26)
                            yield dict(receiver=rx,order=j,subset='natural' if not j else 'dev' if j<=6 else 'reserved' if j<=12 else 'fresh',
                                       classes=n,arm=name,group=cohort,count=int(group.sum()),correct=int(good[group].sum()),
                                       previous_correct=int(prev[group].sum()),kept=int((prev&good&group).sum()),
                                       fixed=int(((diff>0)&group).sum()),broken=int(((diff<0)&group).sum()),
                                       **{'delta_'+str(t):int(v) for t,v in enumerate(changes)})
                    previous=scores


def report(folder,destination,count,accord=False):
    rows=list(results(folder,count,accord=accord))
    with destination.open('x',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('cache',type=Path)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--build',choices=('1-1','14-7'))
    group.add_argument('--report',type=Path)
    parser.add_argument('--count',type=int,default=13)
    parser.add_argument('--first',type=int,default=0,help='First rotation to build, only for --build')
    parser.add_argument('--accord',action='store_true',help='Compare R80 with R78 in the report')
    parser.add_argument('--fit-shots',type=int,choices=(3,4),default=4,help='K3 stress fit or standard K4 internal fit')
    args=parser.parse_args()
    if args.report and args.fit_shots!=4:
        parser.error('Standard rotation reports require K4; use the stress comparison for K3')
    if args.report:
        report(args.cache,args.report,args.count,accord=args.accord)
    else:
        build(args.root,args.cache,args.build,args.count,args.first,shots=args.fit_shots)
