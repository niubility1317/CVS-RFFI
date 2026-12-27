"""Physical K5 leave-one-out diagnostic. No receiver query or classifier prediction inputs."""
import argparse
import csv
from pathlib import Path
import numpy as np

from experiments.pamf_phase2_practical.milkr import scalr_rephase as alg

SOURCE='20261226-phase2-scalr-local-mix03-s2026092701-r20'
WAVE='20261226-phase2-scalr-wave-mix03-s2026092701-r28'


def load(root,rx):
    with np.load(root/SOURCE/'S0Q0'/rx/'local-20.npz',allow_pickle=False) as data:
        ids,y,version=data['ids'],data['y'],data['version'].item()
    with np.load(root/WAVE/'S0Q0'/rx/'wave-20.npz',allow_pickle=False) as data:
        assert data['stage'].item()==version and version.startswith(SOURCE+'/S0Q0/')
        samples=data['support']
    assert len(set(ids))==len(samples)==130 and np.array_equal(y,np.arange(130)//5)
    return ids,y,samples


def width_transfer(x,y,raw,old):
    """Hold the old template and whitening fixed, estimate bandwidth on every identity."""
    model=alg.Adaptation.fit(x,y,raw,old,'old')
    i,j=np.triu_indices(len(y),1)
    same=y[i]==y[j]
    model.width=max(float(np.median(abs(model.phase[i[same]]-model.phase[j[same]]))),1e-5)
    gram=alg.kernels(model.phase,model.phase,raw,alg.band.gram(model.aligned,model.aligned)[0],model.width)
    model.coef,model.bias=alg.wave.fit_operators(gram,y,('old',))
    return model


def audit(root,rx):
    ids,y,x=load(root,rx)
    for fold,(tr,te) in enumerate(alg.wave.physical_folds(y,ids)):
        assert set(ids[tr]).isdisjoint(ids[te])
        a,b,labels=x[tr],x[te],y[tr]
        raw=alg.band.gram(a,a)[0]
        cross=alg.band.gram(b,a)[0]
        i,j=np.triu_indices(len(labels),1)
        for cohort in ('old','new'):
            for parity in (0,1):
                evaluation=((y[te]<6) if cohort=='old' else (y[te]>=6))&(y[te]%2==parity)
                exclude=np.isin(labels,y[te][evaluation])
                eligible=~exclude
                remaining=(labels<6)&eligible
                trials=[('old',remaining,remaining),('template',eligible,remaining),
                        ('width',remaining,eligible),('both',eligible,eligible)]
                # Donors are ordered by registration, never by measured accuracy.
                if cohort=='old':
                    for n in (5,10):
                        which=(labels<6+n)&eligible
                        trials.append(('plus'+str(n),which,which))
                cache={}
                for key,profile_mask,width_mask in trials:
                    assert not (exclude&(profile_mask|width_mask)).any()
                    name=profile_mask.tobytes()
                    if name not in cache:
                        pr=alg.parent.Profile.fit(a[profile_mask])
                        lags,t=alg.correlations(a[profile_mask],pr)
                        ph,aligned=alg.transform(a,pr,lags,t)
                        pv,v=alg.transform(b,pr,lags,t)
                        cache[name]=ph,pv,alg.band.gram(aligned,aligned)[0],alg.band.gram(v,aligned)[0]
                    ph,pv,g,h=cache[name]
                    same=(labels[i]==labels[j])&width_mask[i]&width_mask[j]
                    width=max(float(np.median(abs(ph[i[same]]-ph[j[same]]))),1e-5)
                    gram=alg.kernels(ph,ph,raw,g,width)
                    obs=alg.kernels(pv,ph,cross,h,width)
                    # The complete 26-way, 4-shot classifier is identical in budget across trials.
                    w,bias=alg.wave.fit_operators(gram,labels,())
                    pred=alg.band.normalize(alg.wave.evidence(obs,w,bias)[:,0]).mean(0).argmax(1)
                    yield dict(rx=rx,fold=fold,held=cohort,half=parity,variant=key,
                               profile_classes=len(np.unique(labels[profile_mask])),
                               width_classes=len(np.unique(labels[width_mask])),
                               count=int(evaluation.sum()),correct=int(((pred==y[te])&evaluation).sum()),
                               phase_width=width)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('output',type=Path)
    args=p.parse_args()
    data=[r for rx in ('1-1','14-7') for r in audit(args.root,rx)]
    with args.output.open('x',encoding='utf8',newline='') as f:
        writer=csv.DictWriter(f,list(data[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(data)
