"""Post-score diagnostics for stage-conditioned impostor dependence. No new predictions."""
import csv
import sys

import numpy as np

from experiments.osr.conditional import affine
from experiments.osr.score import verify_predictions
from experiments.pamf_phase2_practical.io import read
from experiments.pamf_phase2_practical.scalr_pilot import runtime


def main(config):
    cfg, _, root = runtime(config)
    assert read(root/'summary/status.json')['complete']
    if cfg['verifier'] == 'signature':
        from experiments.osr import signature as m
        project = m.Signature.project
    else:
        assert cfg['verifier'] == 'conditional'
        from experiments.osr import conditional as m
        project = m.residual
    ids, _ = verify_predictions(root, cfg)
    truth = read(root.parent/cfg['reference_run']/'private/truth.json')
    index = {r['id']: r['y'] for r in truth['queries']}
    assert set(ids) == set(index) and len(ids) == len(index) == 1728
    y = np.array([index[i] for i in ids])
    assert np.array_equal(np.bincount(y), np.full(36, 48))
    fixed = y >= 26
    out = csv.writer(sys.stdout, lineterminator='\n')
    out.writerow(('n', 'matcher', 'rms_corr', 'mean_abs_corr', 'positive_mean',
                  'unknown_mean', 'unknown_sd', 'winner_hit', 'same_template_auc',
                  'true_vs_max', 'opened', 'closed', 'cut', 'odds', 'free', 'deleted',
                  'eligible', 'budget', 'granted'))
    for n in cfg['stages']:
        state = m.Membership.load(root/'osr'/f'state-{n}.npz')
        params = state.gate.params
        with np.load(root/'osr'/f'pred-{n}.npz', allow_pickle=False) as f:
            assert np.array_equal(ids, f['ids']) and list(f['arms']) == list(m.ARMS)
            h = f['evidence'].reshape(len(ids), 4, n)
            decision = f['score'][:, [5, 7]] >= 0
        z = project(h[:, 0], params[f'null_{n}'])
        np.testing.assert_allclose(affine(z, params), h[:, 2:].transpose(1, 0, 2), atol=1e-8)
        known = y < n
        for j, name in enumerate(m.ARMS[4::2]):
            v = z[j, fixed]
            corr = np.corrcoef(v.T)[~np.eye(n, dtype=bool)]
            pos = z[j, known, y[known]]
            same = v[:, y[known]].T
            marks = params[f'rule_{n}'][j]
            assert marks[-1] <= marks[-2]
            increase = decrease = 0
            if n != 6:
                increase = int((fixed & decision[:, j] & ~old[:, j]).sum())
                decrease = int((fixed & ~decision[:, j] & old[:, j]).sum())
            out.writerow((n, name, np.sqrt((corr**2).mean()), abs(corr).mean(), pos.mean(),
                          v.mean(), v.std(), (z[j, known].argmax(1) == y[known]).mean(),
                          (pos[:, None] > same).mean(), (pos[:, None] > v.max(1)).mean(),
                          increase, decrease, *marks))
        old = decision


if __name__ == '__main__':
    main(sys.argv[1])
