"""Post hoc Phase1 V analysis of frozen outputs. Toggle one of six references."""
import argparse
import csv
import json
import os
from pathlib import Path

for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[key] = '1'

import numpy as np

SCENES = ('clean', 'practical_high', 'practical_mid', 'practical_low_suburban',
          'practical_high_urban', 'practical_mid_urban', 'practical_low_urban')
A, B = np.array([(i, j) for i in range(15) for j in range(15)
                 if i // 3 != j // 3 and i % 3 != j % 3]).T
RNG = np.random.default_rng(2026123251)
MASK = np.stack([RNG.permutation(6) < 3 for _ in range(15)])[None, :, None, :]
OWN = np.eye(6, dtype=bool)


def unit(x):
    x = np.asarray(x, dtype=np.float64)
    return x / np.linalg.norm(x, axis=-1, keepdims=True).clip(min=1e-12)


def toggle(g, h, distractors, tau):
    # The five unchanged references can themselves prevent rejection.
    rival = np.where(OWN, -np.inf, distractors).max(-1)
    absent = np.maximum(h, rival)
    ordered = g > absent
    ok = ordered & (g >= tau) & (absent < tau)
    parts = [g <= h, (g > h) & (g <= rival), ordered & (g < tau),
             ordered & (absent >= tau), ok]
    if not np.all(sum(parts) == 1):
        raise ValueError('Inconsistent partition')
    present = np.maximum(g, rival)
    tied = (distractors == present[..., None]) & ~OWN
    credit = (g == present) / (1 + tied.sum(-1))
    return dict(prefer=100 * ((g > h) + .5 * (g == h)).mean(),
                gap=(g - h).mean(), higher=100 * ordered.mean(),
                A=100 * (credit * (g >= tau)).mean(), R=100 * (absent < tau).mean(),
                **{k: 100 * v.mean() for k, v in zip(
                    ('replacement', 'distractor', 'low', 'high', 'switch'), parts)})


def panel(real, virtual, sr, sv, tau):
    rc = unit(sr[:, :, :5].mean(2))[A, None]
    vc = unit(sv[:, :, :, :5].mean(3))[A]
    rq = real[B, :, 5:].swapaxes(1, 2)
    vq = virtual[B, :, :, -1]
    if rq.shape != vq.shape or rq.shape != (120, 15, 6, 160):
        raise ValueError('Unmatched support/query episodes')
    for role, q in [('real', rq), ('proxy', vq)]:
        r = q @ rc.swapaxes(-1, -2)
        v = q @ vc.swapaxes(-1, -2)
        dr, dv = (np.diagonal(z, axis1=-2, axis2=-1) for z in (r, v))
        pairs = [(role, dr, dv)] if role == 'real' else [
            (role, dv, dr),
            ('proxy_same_parent', dv, (q * np.roll(vc, 1, axis=1)).sum(-1))]
        for kind, g, h in pairs:
            for cohort, other in [('real', r), ('proxy', v)]:
                yield kind, cohort, toggle(g, h, other, tau)
            x, y = [toggle(g, h, np.where(mask, r, v), tau) for mask in (MASK, ~MASK)]
            yield kind, 'mixed', {k: (x[k] + y[k]) / 2 for k in x}


def analyse(src, baseline):
    with baseline.open(encoding='utf-8-sig', newline='') as f:
        controls = {(x['seed'], x['model'], x['reference'], x['task']): x
                    for x in csv.DictReader(f) if x['seed'] != 'mean' and x['task'] in ('real', 'reverse')}
    ids = None
    records = []
    for meta in sorted(src.glob('*/*/freeze.json')):
        folder = meta.parent
        seed, model = folder.parts[-2:]
        info = json.loads(meta.read_text(encoding='utf-8'))
        if int(seed) != info['seed'] or info['epoch'] != 75:
            raise ValueError('Unexpected freeze')
        tau = info['thresholds']['open']
        proxy = np.load(folder / 'proxy.npy', allow_pickle=False)
        if proxy.shape != (7, 15, 15, 6, 6, 160):
            raise ValueError('Unexpected proxy array')
        for i, scene in enumerate(SCENES):
            with np.load(folder / (scene + '.npz'), allow_pickle=False) as z:
                if ids is None:
                    ids = z['ids'].copy()
                if not np.array_equal(ids, z['ids']):
                    raise ValueError('Unpaired real probes')
                real = unit(z['z'])
            virtual = unit(proxy[i])
            if i == 0:
                clean = real, virtual
            for ref in (['same'] if not i else ['same', 'clean']):
                support = clean if ref == 'clean' else (real, virtual)
                for role, other, stats in panel(real, virtual, *support, tau):
                    records.append(dict(seed=seed, model=model, reference=ref, scene=scene,
                                        query=role, other=other, **stats))
    checks = 0
    for (seed, model, ref, task), original in controls.items():
        cohort = 'real' if task == 'real' else 'proxy'
        rows = [row for row in records if row['model'] == model and row['seed'] == seed
                and row['reference'] == ref and row['scene'] != 'clean' and row['other'] == cohort]
        for key, role in [('A', cohort), ('R', 'real' if cohort == 'proxy' else 'proxy')]:
            values = [row[key] for row in rows if row['query'] == role]
            if len(values) != 6 or abs(np.mean(values) - float(original[key])) > 1e-7:
                raise ValueError((seed, model, ref, task, key, values, original[key]))
            checks += 1
    if not checks or len(records) != len(controls) // 4 * 13 * 9:
        raise ValueError('Incomplete control panel')
    print(f'{len(records)} rows, {checks} matched A/R controls')
    return records


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('features', type=Path)
    parser.add_argument('controls', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    rows = analyse(args.features, args.controls)
    with args.output.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, rows[0].keys(), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
