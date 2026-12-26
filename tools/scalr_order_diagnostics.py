"""P01 support-only diagnostic of twenty registered arrivals split into groups of five."""
import argparse
import csv
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
from experiments.pamf_phase2_practical.milkr import scalr_cohort as held
from experiments.pamf_phase2_practical.milkr import scalr_modulate as method, scalr_spectral as spectral, scalr_guard as guard, scalr_subband as bands
from experiments.pamf_phase2_practical.milkr.scalr_transfer import physical_folds


def diagnostic(root,rx):
    path = Path('S0Q0')/rx
    with np.load(root/'20261226-phase2-scalr-local-mix03-s2026092701-r20'/path/'local-20.npz',allow_pickle=False) as a:
        y,ids,fixed = a['y'],a['ids'],json.loads(a['fixed'].item())
        stage = a['version'].item()
        features = {k[2:]:a[k] for k in a.files if k.startswith('f_')}
    with np.load(root/'20261226-phase2-scalr-wave-mix03-s2026092701-r28'/path/'wave-20.npz',allow_pickle=False) as a:
        if stage!=a['stage'].item() or not stage.startswith('20261226-phase2-scalr-local-mix03-s2026092701-r20/S0Q0/'):
            raise ValueError('Mismatched observed registration bank')
        x = np.stack((a['support'].real,a['support'].imag),1)
    if not np.array_equal(y,np.repeat(np.arange(26),5)):
        raise ValueError('Expected original P01 support')
    order = np.arange(6,26)
    schemes = dict(blocks=order.reshape(4,5),interleaved=order.reshape(5,4).T,
                   shuffled=np.random.default_rng(3811).permutation(order).reshape(4,5))
    for scheme,groups in schemes.items():
        for index,group in enumerate(groups):
            use = np.concatenate([np.flatnonzero(y==i) for i in np.r_[np.arange(6),group]])
            label = np.repeat(np.arange(11),5)
            counts = {a:np.zeros(4,int) for a in ('unprotected','prefix','relative','modulate',*spectral.CANDIDATES,*guard.NAMES,*bands.NAMES)}
            for tr,te in physical_folds(label,ids[use]):
                support,reader = [],[]
                test = held.subset(features,use[te])
                aux = None
                for lo,hi in [(0,6),(6,11)]:
                    take = tr[(label[tr]>=lo)&(label[tr]<hi)]
                    item = held.inner_step(held.subset(features,use[take]),label[take],ids[use[take]],fixed,support)
                    support.append(item)
                    reader.append(method.votes.Committee.fit(item) if lo else None)
                    aux = method.wave.Wave.append(item,x[use[take]],aux)
                    signal = aux.evaluate(x[use[te]])[2]
                    out,_,local,_ = method.votes.infer(support,reader,test)
                    fused = signal+.5*local
                    state = bands.Bank.fit(replace(item,path='S0Q0'),aux)
                    cross = bands.gram(method.wave.project(x[use[te]]),aux.support)
                    evidence = state.evidence(cross)[0]
                    if not lo:
                        previous = 2.5*out['resample']+fused
                        start = previous+.5*evidence
                now = .25*method.wave.fuse(out['resample'],signal,True)+.75*fused
                scores = dict(unprotected=now,prefix=method.advance(previous,now,1.,1.),
                              relative=method.joint.compare(previous,now,'relative'),
                              modulate=method.compare(previous,now,'modulate'))
                # inner_step is generic. Here the observations are explicitly from S0Q0.
                extra = state.spectral.evaluate(x[use[te]])[0]
                scores.update({key:spectral.update(previous,now,extra,key) for key in spectral.CANDIDATES})
                scores.update({key:guard.update(previous,now,extra,key) for key in guard.NAMES})
                new = now+.5*extra.mean(0)+1.5*evidence
                scores.update({key:bands.advance(start,scores['spectral'],new,key) for key in bands.NAMES})
                truth = label[te]
                ref = item.anchor.evaluate(test,test['z_id'],test['teacher_probs'])['parallel'].argmax(1)
                for name,value in scores.items():
                    if name=='unprotected':
                        value = method.advance(previous,now,1.,0.)
                    correct = (start if name in bands.NAMES else previous).argmax(1)==truth
                    valid = value.argmax(1)==truth
                    counts[name] += [correct.sum(),(correct&~valid).sum(),(valid&(truth>=6)).sum(),
                                     ((ref==truth)&(truth>=6)).sum()]
            for name,(prev,lost,added,control) in counts.items():
                yield dict(rx=rx,order=scheme,group=index+1,method=name,previous_correct=prev,
                           lost=lost,arrival_correct=added,arrival_n=25,R13_correct=control)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    rows = [r for rx in ('1-1','14-7') for r in diagnostic(args.root,rx)]
    with args.output.open('x',encoding='utf-8',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=rows[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


if __name__=='__main__':
    main()
