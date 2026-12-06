"""Read back and independently recompute the frozen Full source results on N607."""

import json
from pathlib import Path

import numpy as np


root = Path.cwd()
run = '20261126-phase1-lora-w24-white-corruption-s2026112991-r01'
out = root / 'runs' / run
release = root / 'releases' / f'{run}-release'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def main():
    runtime = read(release / 'runtime.json')
    state = read(out / 'state.json')
    if state['status'] not in ('SOURCE_SCORED', 'FORMAL_PREDICTING', 'PREDICTIONS_FROZEN'):
        raise ValueError('Wait for independently scored source predictions')
    route = out / 'full_native'
    mark = read(route / 'source-predictions.json')
    evidence = read(route / 'source-scores.json')
    if (runtime['third_prior'] != 'white-corruption' or (out / 'native_residual_w24_v1').exists()
            or mark['status'] != 'PREDICTIONS_FROZEN' or mark['target_reads'] or mark['source_truth_reads']
            or not evidence['source_truth_last'] or evidence['target_reads']):
        raise ValueError('Unexpected Full source scope or scoring order')
    ids, views, modes = (mark[k] for k in ('physical_ids', 'views', 'modes'))
    if len(ids) != 300 or len(set(ids)) != 300:
        raise ValueError('Expected 300 unique and ordered source packets')
    source = Path(runtime['source_root'])
    with np.load(route / 'predictions.npz', allow_pickle=False) as archive:
        prediction = np.stack([archive[view] for view in views])
    with np.load(source / 'V_metadata.npz', allow_pickle=False) as meta:
        physical_ids = meta['ids'].tolist()
        if physical_ids != read(source / 'contract.json')['role_ids']['V']:
            raise ValueError('Source validation ID contract mismatch')
        positions = {key: i for i, key in enumerate(physical_ids)}
        rows = [positions[i] for i in ids]
        truth, receiver = meta['y'][rows], meta['rx_i'][rows]
    if prediction.shape != (7, 7, 300):
        raise ValueError('Expected the complete source-prediction matrix')
    correct = prediction == truth
    primary = evidence['scores']
    paired = {}
    for i, mode in enumerate(modes):
        if correct[:, i].sum(axis=-1).tolist() != [primary[mode]['by_scene'][v] for v in views]:
            raise ValueError('Source score did not reconcile')
    for compare in ('direct', 'all_half', 'archive_noise_half', 'outer_parent_half'):
        delta = correct[:, modes.index('stationary_noise_half')].astype(np.int8) - correct[:, modes.index(compare)]
        amounts = dict(zip(views, delta, strict=True), six=delta[1:])
        paired[compare] = {
            scene: dict(repairs=int((d > 0).sum()), harms=int((d < 0).sum()), net=int(d.sum()),
                        by_receiver={str(int(rx)): int(d[..., receiver == rx].sum())
                                     for rx in np.unique(receiver)})
            for scene, d in amounts.items()
        }
    smoke = read(out / 'smoke.json')
    arms = ('archive_noise', 'stationary_noise')
    fitted = {a: read(out / a / f'w24_{a}-complete.json') for a in arms}
    if any(f['steps'] != 1800 or f['source_parent'] != '20261125-phase1-lora-w24-outer-objective-source-s2026112991-r01' or f['n_calibration'] or f['F_reads'] or f['TX_reads']
           or f['V_reads'] or f['target_reads'] for f in fitted.values()):
        raise ValueError('Fit isolation or budget did not reconcile')
    expected = dict(archive_noise='archived', stationary_noise='equal_center_energy_white')
    if any(fitted[arm]['source_perturbation'] != expected[arm] for arm in arms):
        raise ValueError('Unexpected source corruption recipe')
    print(json.dumps(dict(state=state, commit=runtime['code_commit'], n_physical=len(ids),
                          modes=modes, views=views, fitted=fitted, smoke=smoke,
                          scores=primary, intervals=evidence['paired_contrasts'], paired=paired)))


if __name__ == '__main__':
    main()
