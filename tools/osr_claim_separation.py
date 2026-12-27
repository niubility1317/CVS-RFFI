"""Post-score fixed device pairs. Do not export probes or feed the pairing to a model."""
import csv
import sys

import numpy as np
from scipy.stats import rankdata

from experiments.osr.score import verify_predictions, methods
from experiments.pamf_phase2_practical.io import read
from experiments.pamf_phase2_practical.scalr_pilot import runtime


def separation(known, unknown):
    # Probability a known value exceeds an unknown, with half credit for ties.
    k, u = known.shape[-1], unknown.shape[-1]
    ranks = rankdata(np.concatenate((known,unknown),axis=-1),axis=-1)
    return (ranks[...,:k].sum(-1)-k*(k+1)/2)/(k*u)


def main(config):
    cfg, _, root = runtime(config)
    assert read(root/'summary/status.json')['complete']
    ids, outputs = verify_predictions(root,cfg)
    arms, _ = methods(cfg)
    truth = read(root.parent/cfg['reference_run']/'private/truth.json')
    records = {r['id']:r for r in truth['queries']}
    assert len(ids)==len(records)==1728 and set(ids)==set(records)
    y = np.array([records[t]['y'] for t in ids])
    assert np.array_equal(np.bincount(y), np.full(36,48))
    out = csv.writer(sys.stdout,lineterminator='\n')
    out.writerow(('n','arm','registered','unknown','known_wins','unknown_wins',
                  'known_accepted_wins','unknown_accepted_wins','claim_auc','gate_auc','correct_accept','wrong_claim'))
    roster = truth['roster']
    for n in cfg['stages']:
        pred, decisions = outputs['dura',n]
        with np.load(root/'osr'/f'pred-{n}.npz',allow_pickle=False) as f:
            assert np.array_equal(f['ids'],ids) and roster[:n]==f['names'].tolist()
            vectors = f['evidence'].reshape(len(ids),4,n)
        for j in (1,3,5,7):
            arm = arms[j]
            h = vectors[:,j//2]
            winner = h.argmax(1)
            live = decisions[:,j]>=0
            left = np.stack([np.flatnonzero(y==c) for c in range(n)])
            right = np.stack([np.flatnonzero(y==c) for c in range(26,36)])
            a = np.repeat(left,len(right),axis=0)
            b = np.tile(right,(n,1))
            label = y[a[:,0]]
            own = separation(h[a,label[:,None]],h[b,label[:,None]])
            gate = separation(decisions[a,j],decisions[b,j])
            for idx,(c,ii,jj) in enumerate(zip(label,a,b)):
                wins = winner==c
                out.writerow((n,arm,roster[c],roster[y[jj[0]]],int(wins[ii].sum()),int(wins[jj].sum()),
                              int((wins[ii]&live[ii]).sum()),int((wins[jj]&live[jj]).sum()),
                              own[idx],gate[idx],int((live[ii]&(pred[ii]==c)).sum()),
                              int((live[jj]&(pred[jj]==c)).sum())))


if __name__=='__main__':
    main(sys.argv[1])
