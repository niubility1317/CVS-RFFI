"""Read back and independently recompute the frozen Full source results on N607."""

import json
from pathlib import Path

import numpy as np


root = Path.cwd()
run = '20261126-phase1-lora-w24-unet-coherence-s2026112991-r01'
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
    if (runtime['third_prior'] != 'unet-coherence' or (out / 'native_residual_w24_v1').exists()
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
    if prediction.shape != (7, 8, 300):
        raise ValueError('Expected the complete source-prediction matrix')
    correct = prediction == truth
    primary = evidence['scores']
    paired = {}
    for i, mode in enumerate(modes):
        if correct[:, i].sum(axis=-1).tolist() != [primary[mode]['by_scene'][v] for v in views]:
            raise ValueError('Source score did not reconcile')
    pairs = [('unet_coherence_projected_half', compare)
             for compare in ('direct', 'all_half', 'unet_coherence_control_half', 'frozen_unet_half', 'outer_parent_half')]
    pairs.append(('unet_coherence_projected_full', 'unet_coherence_control_full'))
    for candidate, compare in pairs:
        delta = correct[:, modes.index(candidate)].astype(np.int8) - correct[:, modes.index(compare)]
        amounts = dict(zip(views, delta, strict=True), six=delta[1:])
        paired[compare] = {
            scene: dict(repairs=int((d > 0).sum()), harms=int((d < 0).sum()), net=int(d.sum()),
                        by_receiver={str(int(rx)): int(d[..., receiver == rx].sum())
                                     for rx in np.unique(receiver)})
            for scene, d in amounts.items()
        }
    smoke = read(out / 'smoke.json')
    arms = ('unet_coherence_control', 'unet_coherence_projected')
    fitted = {a: read(out / a / f'w24_{a}-complete.json') for a in arms}
    isolation = ('F_reads', 'TX_reads', 'V_reads', 'target_reads', 'practical_reads', 'trace_reads')
    if any(f['steps'] != 9000 or f['unet_parent'] != '20261126-phase1-lora-w24-packet-unet-fidelity-s2026112991-r01' or f['initialization'] != 'source_unet'
           or [f[k] for k in ('n_fit', 'n_held', 'n_calibration')] != [20000, 500, 0]
           or any(f[k] != 0 for k in isolation) for f in fitted.values()):
        raise ValueError('Fit isolation or budget did not reconcile')
    if fitted[arms[0]]['coherence_projected'] or not fitted[arms[1]]['coherence_projected']:
        raise ValueError('Unexpected projected coherence flags')
    print(json.dumps(dict(state=state, commit=runtime['code_commit'], n_physical=len(ids),
                          modes=modes, views=views, fitted=fitted, smoke=smoke,
                          scores=primary, intervals=evidence['paired_contrasts'], paired=paired)))


if __name__ == '__main__':
    main()
