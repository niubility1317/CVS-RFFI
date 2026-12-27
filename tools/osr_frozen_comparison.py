"""Pair R47 controls with aggregate-only WiSig experiments on frozen scores."""
import csv
import sys

import numpy as np
from experiments.pamf_phase2_practical.io import read
from experiments.pamf_phase2_practical.scalr_pilot import runtime


def main(config):
    cfg, _, root = runtime(config)
    assert cfg['verifier']=='day_subspace' and read(root/'summary/status.json')['complete']
    old = root.parent/cfg['axis_ref']
    rounds = {i:root.parent/(root.name[:-2]+str(i)) for i in (47,48,49,50,51)}
    assert old==rounds[47]
    statuses={i:read(p/'summary/status.json') for i,p in rounds.items()}
    assert all(z['complete'] and z['classifier_ref']==cfg['classifier_ref'] for z in statuses.values())
    out = csv.writer(sys.stdout, lineterminator='\n')
    out.writerow(('n','round','arm','column','margin_change','max_abs_change','decision_change','records'))
    for n,sid in zip(cfg['stages'],cfg['splits'],strict=True):
        with np.load(old/'osr'/f'pred-{n}.npz',allow_pickle=False) as f:
            ids, names = f['ids'],f['names']
            ref = f['score'][:,f['arms'].tolist().index('center_event')]
            assert str(f['split'])==sid and len(ids)==len(ref)==1728
        for i, folder in rounds.items():
            with np.load(folder/'osr'/f'pred-{n}.npz',allow_pickle=False) as f:
                assert str(f['split'])==sid and np.array_equal(ids,f['ids']) and np.array_equal(names,f['names'])
                arms = f['arms'].tolist()
                for arm in dict.fromkeys((statuses[i]['primary'],'center_event')):
                    if arm not in arms:
                        continue
                    j=arms.index(arm)
                    z=f['score'][:,j]
                    assert np.isfinite(z).all()
                    diff=int(((z>=0)!=(ref>=0)).sum())
                    if arm=='center_event':
                        assert diff==0
                    out.writerow((n,i,arm,j,int((z!=ref).sum()),float(abs(z-ref).max()),diff,len(z)))


if __name__=='__main__':
    main(sys.argv[1])
