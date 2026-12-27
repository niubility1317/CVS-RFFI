"""Post-score directional energy checks. No trained parameters, thresholds, or prediction output."""
import csv
import sys

import numpy as np

from experiments.osr import day_subspace as d
from experiments.osr.cycle_pair import cached_prefix
from experiments.pamf_phase2_practical.io import read
from experiments.pamf_phase2_practical.scalr_pilot import runtime


def energy(x):
    """Trace components on balanced TX x day x packet blocks, with finite-sample corrections."""
    k = x.shape[2]
    means = x.mean(2)
    repeat = x.var(axis=2, ddof=1).sum(-1).mean()
    day_means = means.var(axis=1, ddof=1).sum(-1).mean()
    device = means.mean(1).var(axis=0, ddof=1).sum()
    return np.array([repeat, day_means-repeat/k, device-day_means/x.shape[1]])


def main(config):
    cfg, _, root = runtime(config)
    assert cfg['verifier']=='day_subspace' and read(root/'summary/status.json')['complete']
    with np.load(root/'osr/pred-26.npz',allow_pickle=False) as f:
        ids = f['ids']
        assert tuple(f['arms'])==d.ARMS
    model = d.Membership.load(root/'osr/state-26.npz')
    truth = read(root.parent/cfg['reference_run']/'private/truth.json')
    records = {r['id']:r for r in truth['queries']}
    assert set(ids)==set(records) and len(ids)==len(records)==1728
    y,t = (np.array([records[q][k] for q in ids]) for k in ('y','day'))
    assert len(np.unique(t))==2 and model.names==tuple(truth['roster'][:26])
    x = cached_prefix(root.parent/cfg['mirror_ref']/'prediction-input','query',ids)
    metric = d.mapping(model.gate.params, 5, False)
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow(('role','path','view','width','rank','mode','repeat','day','device',
                     'removed_repeat','removed_day','removed_device'))
    for role, classes in [('known',range(26)),('permanent',range(26,36))]:
        index = np.array([[np.flatnonzero((y==c)&(t==date)) for date in np.unique(t)] for c in classes])
        assert index.shape==(len(classes),2,24)
        for (view, width),(vectors,gain,_) in zip(d.w.VIEWS,metric,strict=True):
            if width==64:
                continue
            z = x[:,view,:width][index].astype(float)
            overall = energy(z)
            for name,weight in [('projection',np.ones_like(gain)),('day_soft',1-(1+gain)**2)]:
                removed = energy((z@vectors.T)*np.sqrt(weight))
                # The two subspaces are orthogonal. Measure before per-record normalization.
                writer.writerow((role,'raw' if view<21 else 'dura',view%21-8,width,len(vectors),
                                 name,*overall,*removed))


if __name__=='__main__':
    main(sys.argv[1])
