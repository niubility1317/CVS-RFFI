"""Attribute completed r49 openings to exclusive or overlapping decision paths.

This is a scoring-side table only. Use frozen margins and cuts without fitting or
changing any prediction. The previous stage's real decision remains the baseline.
"""
import csv
import sys

import numpy as np

from experiments.osr import admission
from experiments.osr.score import verify_predictions, methods
from experiments.pamf_phase2_practical.io import read
from experiments.pamf_phase2_practical.scalr_pilot import runtime


def paths(h, counts, cuts, previous, current, global_margin):
    last = counts[-2]
    recheck = admission.history(h, h, counts[:-1], cuts[:-1])[:, 1] >= 0
    tests, win, _ = admission.values(h, h, last)
    entry = (win >= 0) & ((tests[:, 1] >= cuts[-1, 2, 1]) | bool(cuts[-1, 2, 5]))
    accepted = (global_margin >= 0) & (recheck | entry)
    np.testing.assert_array_equal(accepted, current >= 0)
    opened = (previous < 0) & accepted
    masks = [opened & recheck & ~entry, opened & recheck & entry, opened & ~recheck & entry]
    np.testing.assert_array_equal(np.sum(masks, axis=0), opened.astype(int))
    return dict(zip(('refit_only', 'both', 'entry_only'), masks))


def main(config):
    cfg, _, root = runtime(config)
    assert cfg['verifier']=='registration_wccn' and read(root/'summary/status.json')['complete']
    ids, predictions = verify_predictions(root, cfg)
    truth = read(root.parent/cfg['reference_run']/'private/truth.json')
    roster = truth['roster']
    labels = {r['id']: r['y'] for r in truth['queries']}
    assert set(ids)==set(labels) and len(ids)==len(labels)==1728
    y = np.array([labels[i] for i in ids])
    arms, primary = methods(cfg)
    j = arms.index(primary)
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow(('from','to','path','route','role','opened','correct','wrong','nominated_new','old_winner'))
    for last, n in zip(cfg['stages'], cfg['stages'][1:]):
        with np.load(root/'osr'/f'pred-{n}.npz',allow_pickle=False) as f:
            assert np.array_equal(ids, f['ids']) and f['names'].tolist()==roster[:n]
            h = f['evidence'].reshape(len(y),4,n)[:,j//2]
        with np.load(root/'osr'/f'state-{n}.npz',allow_pickle=False) as f:
            counts, cuts = f['counts'].tolist(), f['cuts'][:, j//2]
            assert counts[-2:]==[last,n]
        for path in ('raw','dura'):
            pred, now = predictions[path,n]
            prev = predictions[path,last][1]
            routes = paths(h,counts,cuts,prev[:,j],now[:,j],now[:,j-1])
            for key, opened in routes.items():
                for role, group in [('existing',y<last),('batch',(y>=last)&(y<n)),
                                    ('future',(y>=n)&(y<26)),('permanent',y>=26)]:
                    mask = group & opened
                    count = lambda event: int((mask&event).sum())
                    writer.writerow((last,n,path,key,role,int(mask.sum()),count(pred==y),
                                     count((y<n)&(pred!=y)),count(pred>=last),count(h.argmax(1)<last)))


if __name__=='__main__':
    main(sys.argv[1])
