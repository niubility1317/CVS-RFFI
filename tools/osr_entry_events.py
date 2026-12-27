"""Truth-side paired joint outcomes when prior decisions depend on the version history."""
import csv
import sys

import numpy as np

from experiments.osr.score import verify_predictions, methods
from experiments.pamf_phase2_practical.io import read
from experiments.pamf_phase2_practical.scalr_pilot import runtime


def main(config):
    cfg, _, root = runtime(config)
    assert cfg['verifier']=='versioned_admission' and read(root/'summary/status.json')['complete']
    ids, outputs = verify_predictions(root, cfg)
    truth = read(root.parent/cfg['reference_run']/'private/truth.json')
    labels = {r['id']: r['y'] for r in truth['queries']}
    assert set(ids)==set(labels) and len(ids)==len(labels)==1728
    y = np.array([labels[i] for i in ids])
    arms, primary = methods(cfg)
    writer = csv.writer(sys.stdout, lineterminator='\n')
    if '--origins' in sys.argv:
        writer.writerow(('from','to','unknown','winner','raw_nomination','dura_nomination','count'))
        names = truth['roster']
        for last,n in zip(cfg['stages'],cfg['stages'][1:]):
            raw, now = outputs['raw',n]
            dura, _ = outputs['dura',n]
            prev = outputs['raw',last][1]
            j = arms.index(primary)
            opened = (prev[:,j]<0) & (now[:,j]>=0) & (y>=cfg['stages'][-1])
            with np.load(root/'osr'/f'pred-{n}.npz',allow_pickle=False) as f:
                assert np.array_equal(f['ids'],ids) and f['names'].tolist()==names[:n]
                h = f['evidence'].reshape(len(ids),4,n)[:,j//2]
            winner = last + h[:,last:].argmax(1)
            assert np.all(h[opened,last:].max(1)>=h[opened,:last].max(1))
            groups, counts = np.unique(np.column_stack((y,winner,raw,dura))[opened],
                                       return_counts=True,axis=0)
            for group,count in zip(groups, counts):
                writer.writerow((last,n,*(names[i] for i in group),count))
        return
    writer.writerow(('path','from','to','arm','role','count','joint_gain','joint_loss',
                     'joint_shared','correct_blocked','wrong_blocked','unknown_blocked',
                     'new_open','shared_open','prevented_open','closed','rejected_both'))
    for last,n in zip(cfg['stages'],cfg['stages'][1:]):
        for path in cfg['paths']:
            pred, now = outputs[path,n]
            prev = outputs[path,last][1]
            before, after = prev[:,5]>=0, now[:,5]>=0
            baseline = ~before & after
            for j in (6,7):
                earlier, current = prev[:,j]>=0, now[:,j]>=0
                assert not np.any(earlier&~before) and not np.any(current&~after)
                blocked = after & ~current
                opened = ~earlier & current
                for role,mask in [('old',y<last),('batch',(y>=last)&(y<n)),
                                  ('future',(y>=n)&(y<26)),('permanent',y>=26)]:
                    count = lambda z: int((mask & z).sum())
                    hit = (pred==y) & (role=='batch')
                    writer.writerow((path,last,n,arms[j],role,int(mask.sum()),
                        count(hit & opened & ~baseline),count(hit & baseline & ~opened),
                        count(hit & baseline & opened),count(blocked & (pred==y)),
                        count(blocked & (y<n) & (pred!=y)),count(blocked & (y>=n)),
                        count(opened & ~baseline),count(opened & baseline),
                        count(baseline & ~opened),count(earlier & ~current),count(~earlier & ~current)))


if __name__=='__main__':
    main(sys.argv[1])
