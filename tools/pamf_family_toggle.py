"""Post hoc analysis on the fixed analytic Phase1 development populations."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from experiments.pamf_open_ground.metrics import unit
from experiments.pamf_open_ground.synthetic import FRESH, schedule
from tools.pamf_registration_toggle import toggle


def auc(known, unknown):
    gap = known[..., None] - unknown[:, None, :]
    return ((gap > 0) + 0.5 * (gap == 0)).mean(axis=-1)


def measure(z, seed, tau):
    if z.shape != (6, 36, 11, 160) or not np.isfinite(z).all():
        raise ValueError('Incomplete analytic features')
    z = unit(z.astype(float))
    trials = schedule(seed, 30)
    a, b, s, k, u = [np.array(field) for field in zip(*trials)]
    outside = np.array([np.flatnonzero(~np.isin(np.arange(36) % 18, row % 18)) for row in k])
    if outside.shape != (180, 24) or not np.array_equal((k + 18) % 36, u):
        raise ValueError('Incorrect family draw')
    gallery = unit(z[a, :, :5].mean(2))
    queries = z[b, :, 5 + s]
    batch = np.arange(len(k))[:, None]
    registered = gallery[batch, k]
    q = queries[batch, k]
    scores = q @ registered.transpose(0, 2, 1)
    own = scores.diagonal(axis1=-2, axis2=-1)
    hits = scores.max(-1)
    credit = (own == hits) / (scores == hits[..., None]).sum(-1)
    sibling = (queries[batch, u] @ registered.transpose(0, 2, 1)).max(-1)
    far = (queries[batch, outside] @ registered.transpose(0, 2, 1)).max(-1)
    alt = (q * gallery[batch, u]).sum(-1)
    wins = auc(hits, sibling)
    ref = toggle(own, alt, scores, tau)
    different = q @ gallery[batch, outside].transpose(0, 2, 1)
    pair = own[..., None] - different
    return dict(auc=100 * wins.mean(), oscr=100 * (wins * credit).mean(),
                R=100 * (sibling < tau).mean(), A=100 * ((hits >= tau) * credit).mean(),
                closed6=100 * credit.mean(), other_auc=100 * auc(hits, far).mean(),
                other_R=100 * (far < tau).mean(), other_prefer=100 * ((pair > 0) + .5 * (pair == 0)).mean(),
                **{'toggle_' + key: val for key, val in ref.items()})


def analyse(root, controls):
    expected = {}
    for file in controls:
        with file.open(encoding='utf-8-sig') as f:
            for x in csv.DictReader(f):
                field = 'native' if x['version'] in ('E50', 'repl_e75') else 'open'
                if x['readout'] == field:
                    expected[x['version'], int(x['seed']), x['phase']] = x
    rows = []
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        model = folder.name
        meta = json.loads((folder / 'freeze.json').read_text(encoding='utf-8'))
        tau = (meta['initial_tau'] if model == 'E50' else
               meta['thresholds']['native' if model == 'repl_e75' else 'open'])
        for seed in FRESH:
            for phase, prefix in [('before', 'clean_'), ('after', '')]:
                features = np.load(folder / f'{prefix}{seed}.npy', allow_pickle=False)
                stats = measure(features, seed, tau)
                ref = expected[model, seed, phase]
                for key in ('auc', 'oscr', 'R', 'A', 'closed6'):
                    if abs(stats[key] - float(ref[key])) > 1e-6:
                        raise ValueError((model, seed, phase, key, stats[key], ref[key]))
                rows.append(dict(version=model, population=seed, phase=phase, **stats))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('controls', nargs='+', type=Path)
    args = parser.parse_args()
    result = analyse(args.source, args.controls)
    with args.output.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, result[0].keys(), lineterminator='\n')
        writer.writeheader()
        writer.writerows(result)
    print(f'{len(result)} conditions, {5 * len(result)} matched controls')
