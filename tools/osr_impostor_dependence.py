"""Compare simultaneous impostor scores to independent draws, after all predictions are frozen."""
import csv
import sys
import numpy as np


def dependence(positive, unknown):
    """Use the empirical unknown population for scoring only. Columns need not be exchangeable."""
    threshold = positive[:, None]
    p = np.column_stack([np.searchsorted(np.sort(col), positive, side='left') / len(col)
                         for col in unknown.T])
    observed = (threshold > unknown.max(1)).mean(1)
    iid = p.mean(1)**p.shape[1]
    independent = p.prod(1)
    floor = np.maximum(1-(1-p).sum(1), 0.)
    ceiling = p.min(1)
    assert (floor <= observed+1e-12).all() and (observed <= ceiling+1e-12).all()
    # Aggregated across all pairs, including the most extreme positive scores.
    counts = np.sum(1.-p)
    failures = np.sum(1.-observed)
    return [p.mean(), iid.mean(), independent.mean(), observed.mean(), floor.mean(),
            ceiling.mean(), counts/failures if failures else None]


def main(config):
    from experiments.pamf_phase2_practical.io import read
    from experiments.pamf_phase2_practical.scalr_pilot import runtime
    from experiments.osr.score import methods, verify_predictions
    cfg, _, root = runtime(config)
    assert read(root/'summary/status.json')['complete']
    ids, _ = verify_predictions(root, cfg)
    arms, _ = methods(cfg)
    truth = read(root.parent/cfg['reference_run']/'private/truth.json')
    index = {r['id']: r['y'] for r in truth['queries']}
    assert len(index) == len(ids) == 1728 and set(index) == set(ids)
    y = np.array([index[i] for i in ids])
    assert np.array_equal(np.bincount(y), np.full(36, 48))
    out = csv.writer(sys.stdout, lineterminator='\n')
    out.writerow(('n', 'matcher', 'population', 'probes', 'random_single', 'iid', 'independent',
                  'observed', 'lower', 'upper', 'mean_exceedances_if_failed'))
    for n in cfg['stages']:
        with np.load(root/'osr'/f'pred-{n}.npz', allow_pickle=False) as f:
            assert np.array_equal(ids, f['ids']) and list(f['arms']) == list(arms)
            h = f['evidence'].reshape(len(ids), 4, n)
        for j, name in enumerate(arms[:4:2]+arms[5::2] if cfg['verifier']=='compact_bank' else arms[::2]):
            s = h[:, j]
            for tag, mask in (('base', y < 6), ('all', y < n)):
                pos = s[mask, y[mask]]
                out.writerow((n, name, tag, len(pos), *dependence(pos, s[y >= 26])))


if __name__ == '__main__':
    main(sys.argv[1])
