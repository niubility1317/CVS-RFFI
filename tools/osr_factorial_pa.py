"""Paired changes along three axes of the PA experiment. Only frozen predictions."""
import csv
import sys
from itertools import product

import numpy as np
from scipy.stats import rankdata

from experiments.osr import crossed_strength as new,identity_mixture as old
from experiments.osr.score import verify_predictions
from experiments.pamf_phase2_practical.io import read
from experiments.pamf_phase2_practical.scalr_pilot import runtime


def auc(score,pos,neg):
    k,m=int(pos.sum()),int(neg.sum())
    assert k and m
    r=rankdata(np.r_[score[pos],score[neg]])
    return (r[:k].sum()-k*(k+1)/2)/(k*m)


def main(config):
    cfg,_,root=runtime(config)
    prior=root.parent/cfg['mixture_ref']
    assert cfg['verifier']=='crossed_strength'
    for d in (prior,root):
        assert read(d/'summary/status.json')['complete']
    ids,outputs=verify_predictions(root,cfg)
    truth=read(root.parent/cfg['reference_run']/'private/truth.json')
    by_id={v['id']:v for v in truth['queries']}
    assert len(ids)==len(by_id)==1728 and set(ids)==set(by_id)
    y,day=(np.array([by_id[i][key] for i in ids]) for key in ('y','day'))
    out=csv.writer(sys.stdout,lineterminator='\n')
    out.writerow(('path','n','subset','axis','from_arm','to_arm','start','end',
                  'correct_gain','correct_loss','wrong_added','wrong_prevented',
                  'unknown_added','unknown_prevented','fixed_added','fixed_prevented',
                  'auc_diff','increment_miss_diff','auc_known_min','auc_known_max',
                  'auc_unknown_min','auc_unknown_max','positive_delta','negative_delta'))
    for n in cfg['stages']:
        with np.load(prior/'osr'/f'pred-{n}.npz',allow_pickle=False) as a, \
                np.load(root/'osr'/f'pred-{n}.npz',allow_pickle=False) as b:
            assert np.array_equal(ids,a['ids']) and np.array_equal(ids,b['ids'])
            assert a['names'].tolist()==b['names'].tolist()==truth['roster'][:n]
            assert str(a['split'])==str(b['split']) and str(a['space'])==str(b['space'])
            assert tuple(a['arms'])==old.ARMS and tuple(b['arms'])==new.ARMS
            assert np.array_equal(a['evidence'],b['evidence']) and np.array_equal(a['witness'],b['witness'])
            p,q=a['score'],b['score']
            np.testing.assert_allclose(p[:,:4],q[:,:4],atol=1e-10)
            assert np.array_equal(p[:,:4]>=0,q[:,:4]>=0)
        with np.load(prior/'osr'/f'state-{n}.npz',allow_pickle=False) as a, \
                np.load(root/'osr'/f'state-{n}.npz',allow_pickle=False) as b:
            np.testing.assert_array_equal(a[f'mix_{n}'],b[f'mix_{n}'])
        cells={}
        for direction,weight,scope in product(range(2),repeat=3):
            source,arms=(p,old.ARMS) if direction==weight else (q,new.ARMS)
            index=4+2*direction+scope
            cells[direction,weight,scope]=arms[index],source[:,index]
        base=q[:,3]>=0
        for label,mask in [('all',np.ones(len(y),bool))]+[(d,day==d) for d in np.unique(day)]:
            known=(y<n)&mask
            unknown=(y>=n)&mask
            fixed=(y>=26)&mask
            data={}
            for key,(arm,score) in cells.items():
                # Remove one TX at a time using the exact per-device pair matrix.
                a=np.stack([score[mask&(y==i)] for i in range(n)])
                b=np.stack([score[mask&(y==i)] for i in range(n,36)])
                diff=a[:,None,:,None]-b[None,:,None,:]
                pairs=((diff>0)+.5*(diff==0)).mean((2,3))
                overall=auc(score,known,unknown)
                assert abs(pairs.mean()-overall)<1e-10
                data[key]=(arm,score>=0,score-q[:,3],pairs)
            for axis,name in enumerate(('direction','strength','scope')):
                for key,(a_name,a,delta_a,ca) in data.items():
                    if key[axis]:
                        continue
                    alt=list(key)
                    alt[axis]=1
                    alt=tuple(alt)
                    b_name,b,delta_b,cb=data[alt]
                    added=b&~a
                    lost=a&~b
                    diff=cb-ca
                    left=(diff.sum()-diff.sum(1))/((n-1)*(36-n))
                    right=(diff.sum()-diff.sum(0))/(n*(35-n))
                    for path in cfg['paths']:
                        pred=outputs[path,n][0]
                        good=known&(pred==y)
                        wrong=known&(pred!=y)
                        hit_a=auc(delta_a,wrong&base,fixed&base)
                        hit_b=auc(delta_b,wrong&base,fixed&base)
                        flips=[added&good,lost&good,added&wrong,lost&wrong,
                               added&unknown,lost&unknown,added&fixed,lost&fixed]
                        out.writerow((path,n,label,name,a_name,b_name,''.join(map(str,key)),
                                      ''.join(map(str,alt)),*[r.sum() for r in flips],diff.mean(),
                                      hit_b-hit_a,left.min(),left.max(),right.min(),right.max(),
                                      (mask&(delta_b>delta_a)).sum(),(mask&(delta_b<delta_a)).sum()))


if __name__=='__main__':
    main(sys.argv[1])
