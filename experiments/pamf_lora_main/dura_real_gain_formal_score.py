"""Independent, post-freeze paired scoring for the phase-gain formal runs."""
import argparse
import os
from pathlib import Path
import zipfile

import numpy as np

from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main.data import CLASSES, TARGET, label_ids, packet_indices, recording

VIEWS = ('clean', 'practical_high', 'practical_mid', 'practical_low_suburban',
         'practical_high_urban', 'practical_mid_urban', 'practical_low_urban')
MODES = ('direct', 'dura', 'real_gain', 'candidate')
PREVIOUS = 'previous_1200'
DRAWS, BOOTSTRAP_SEED = 2000, 2026114681


def load_vector(path, count, classes):
    result = np.load(path, allow_pickle=False)
    if result.shape != (count,) or result.dtype != np.int16 or ((result < 0) | (result >= classes)).any():
        raise ValueError(f'Invalid frozen decision array: {path}')
    return result


def validate_frozen(root, count, mode=None):
    meta = read(root / 'predictions-frozen.json')
    if meta['status'] != 'PREDICTIONS_FROZEN' or meta['views'] != list(VIEWS):
        raise ValueError(f'Incomplete formal predictions: {root}')
    if count is not None and meta.get('count') != count:
        raise ValueError(f'Unexpected number of physical packets: {root}')
    if mode is not None and meta.get('mode', meta.get('modes')) not in (mode, [mode]):
        raise ValueError(f'Unexpected frozen mode: {root}')
    if meta.get('TX_truth_reads', meta.get('target_truth_read')) not in (0, False):
        raise ValueError(f'Prediction must complete without target truth: {root}')
    return meta


def bootstrap_interval(values, receiver, rng):
    """Within-RX packet bootstrap; all six views move together for six-scene mean."""
    lo, hi = int(values.min()), int(values.max())
    support = np.arange(lo, hi + 1, dtype=np.int64)
    total = np.zeros(DRAWS, dtype=np.int64)
    for rx in np.unique(receiver):
        block = values[receiver == rx]
        histogram = np.bincount(block.astype(np.int64) - lo, minlength=len(support))
        total += rng.multinomial(len(block), histogram / len(block), size=DRAWS) @ support
    return np.quantile(total, [.025, .975]).tolist()


def summarize(predictions, labels, groups, exposure):
    n = len(labels)
    modes = (*MODES, PREVIOUS) if PREVIOUS in predictions else MODES
    controls = tuple(name for name in modes if name != 'candidate')
    if set(predictions) != set(modes) or any(p.shape != (len(VIEWS), n) for p in predictions.values()):
        raise ValueError('Complete matched mode/view matrix required')
    hits = {name: values == labels[None, :] for name, values in predictions.items()}
    readouts = {}
    for name, ok in hits.items():
        counts = ok.sum(1)
        readouts[name] = dict(counts=dict(zip(VIEWS, counts.tolist(), strict=True)),
                              accuracy=dict(zip(VIEWS, (counts/n).tolist(), strict=True)),
                              six_correct=int(counts[1:].sum()), six_accuracy=float(counts[1:].sum()/(6*n)))
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    pairs = {}
    for ref in controls:
        delta = hits['candidate'].astype(np.int8) - hits[ref].astype(np.int8)
        pairs[ref] = {}
        for index, view in enumerate((*VIEWS, 'six_scene')):
            block = delta[index:index+1] if index < len(VIEWS) else delta[1:]
            packet = block.sum(0, dtype=np.int16)
            denom = n if index < len(VIEWS) else 6*n
            interval = bootstrap_interval(packet, groups['receiver'], rng)
            pairs[ref][view] = dict(repaired=int((block > 0).sum()), harmed=int((block < 0).sum()),
                                    net=int(block.sum()), difference_pp=float(100*block.sum()/denom),
                                    ci95_net=interval, ci95_difference_pp=[100*x/denom for x in interval])
    breakdown = {}
    for field, values in groups.items():
        breakdown[field] = {}
        for group in np.unique(values):
            mask = values == group
            item = {'n': int(mask.sum()), 'modes': {}, 'candidate_vs': {}}
            for name, ok in hits.items():
                counts = ok[:, mask].sum(1)
                item['modes'][name] = dict(counts=dict(zip(VIEWS, counts.tolist(), strict=True)),
                                           six_correct=int(counts[1:].sum()))
            for ref in controls:
                d = hits['candidate'][:, mask].astype(np.int8) - hits[ref][:, mask].astype(np.int8)
                item['candidate_vs'][ref] = {view: {'repaired': int((row > 0).sum()),
                    'harmed': int((row < 0).sum()), 'net': int(row.sum())}
                    for view, row in zip((*VIEWS, 'six_scene'), (*d, d[1:].reshape(-1)), strict=True)}
            breakdown[field][str(group)] = item
    candidate = readouts['candidate']
    checks = {'six': candidate['six_correct'] >= max(readouts[x]['six_correct'] for x in ('dura', 'real_gain')),
              'low_urban': candidate['counts']['practical_low_urban'] >= max(readouts[x]['counts']['practical_low_urban'] for x in ('dura', 'real_gain')),
              'clean': candidate['counts']['clean'] >= max(readouts[x]['counts']['clean'] for x in ('dura', 'real_gain'))}
    return dict(status='ANALYZED', truth_last=True, n_physical=n, views=list(VIEWS), exposure=exposure,
                bootstrap=dict(draws=DRAWS, seed=BOOTSTRAP_SEED, strata='receiver; same packet indices across all views'),
                readouts=readouts, paired=pairs, groups=breakdown,
                numeric_acceptance=checks, all_three_numeric_checks_pass=all(checks.values()),
                group_review='Review all receiver, transmitter, day and scene differences before final acceptance.')


def previous_fit(root, count, source):
    proof = validate_frozen(root, count, 'fusion')
    if not source or proof.get('source_run') != source:
        raise ValueError('Expected the registered 1,200-step R17 formal predictions')
    return proof


def score_wisig(project, output, candidate_run='20261129-phase1-wisig-phasegain-formal-s2026114665-r01',
                *, exclude_panels=(), expected_excluded=None, previous_run=None, previous_source=None):
    runs = Path(project) / 'runs'
    candidate = runs/candidate_run
    base = runs/'20261128-phase1-wisig-dura-formal-control-s2026114425-r01'
    real = runs/'20261128-phase1-wisig-realgain-formal-control-s2026114417-r01'
    n = 168000
    meta = validate_frozen(candidate, n)
    if meta.get('modes') not in (['phase_gain'], ['fusion']):
        raise ValueError('Expected fixed phase-gain or explored fusion candidate')
    validate_frozen(base, n)
    validate_frozen(real, n, 'real_gain')
    ids = np.load(candidate/'physical_ids.npy', allow_pickle=False)
    if ids.shape != (n,) or len(np.unique(ids)) != n or any(not np.array_equal(ids, np.load(p/'physical_ids.npy', allow_pickle=False)) for p in (base, real)):
        raise ValueError('Formal control and candidate physical IDs must match exactly')
    predictions = {name: [] for name in MODES}
    previous = runs / previous_run if previous_run is not None else None
    if previous is not None:
        previous_fit(previous, n, previous_source)
        if not np.array_equal(ids, np.load(previous / 'physical_ids.npy', allow_pickle=False)):
            raise ValueError('The 1,200-step WiSig population must match exactly')
        predictions[PREVIOUS] = []
    for view in VIEWS:
        a = np.load(base/f'{view}.prediction.npy', allow_pickle=False)
        if a.shape != (2, n) or a.dtype != np.int16 or ((a < 0) | (a >= 6)).any():
            raise ValueError('Invalid frozen direct/DURA control')
        predictions['direct'].append(a[0])
        predictions['dura'].append(a[1])
        predictions['real_gain'].append(load_vector(real/f'{view}.prediction.npy', n, 6))
        predictions['candidate'].append(load_vector(candidate/f'{view}.prediction.npy', n, 6))
        if previous is not None:
            predictions[PREVIOUS].append(load_vector(previous / f'{view}.prediction.npy', n, 6))
    predictions = {key: np.stack(value) for key, value in predictions.items()}
    if exclude_panels:
        panel_ids = set()
        for name in exclude_panels:
            panel = read(runs/name/'panel.json')
            if panel['status'] != 'FIXED_BEFORE_PREDICTION' or len(set(panel['physical_ids'])) != panel['count']:
                raise ValueError(f'Invalid registered screen panel: {name}')
            panel_ids.update(panel['physical_ids'])
        keep = ~np.isin(ids, tuple(panel_ids))
        if expected_excluded != len(panel_ids) or int((~keep).sum()) != len(panel_ids):
            raise ValueError('Registered screen exclusion does not match the formal physical population')
    # Target truth is opened only after all formal arrays above have passed.
    truth = read(runs/'20260927-phase1-baselines-final-clean-satellite-m5-r01/data/truth.json')
    rows = [truth[str(x)] for x in ids]
    labels = np.asarray([row['label'] for row in rows], dtype=np.int16)
    groups = {key: np.asarray([row[key] for row in rows]) for key in ('receiver', 'label', 'day')}
    result = summarize(predictions, labels, groups,
                       'Historical full benchmark, receivers, and prior goal development panels exposed.')
    result['dataset'] = 'WiSig'; result['dura_identity'] = 'fixed WiSig DURA v1 Graph/RR'
    if exclude_panels:
        result['development_panels_excluded'] = dict(count=len(panel_ids), panels=list(exclude_panels),
            **summarize({k:v[:,keep] for k,v in predictions.items()}, labels[keep],
                        {k:v[keep] for k,v in groups.items()},
                        'Registered local screen IDs excluded. Historical benchmark exposure remains.'))
    write(Path(output), result)


def score_lora(prediction_root, control_root, historical_root, dataset, output, *, exclude_panel=None,
               previous=None, previous_source=None):
    candidate, base, hist = map(Path, (prediction_root, control_root, historical_root))
    cmeta, bmeta = validate_frozen(candidate, None), validate_frozen(base, None, 'adapted_r69')
    if cmeta.get('mode') not in ('phase_gain', 'fusion'):
        raise ValueError('Expected fixed phase-gain or explored fusion candidate')
    if any(meta['receivers'] != list(TARGET) or meta['per_receiver'] != 2000 for meta in (cmeta, bmeta)):
        raise ValueError('Full registered LoRa receiver set and 2000 packets are required')
    parts = sorted(hist.glob('full_native-*'))
    archives = {}
    for part in parts:
        meta = read(part/'complete.json')
        if (meta['status'] != 'PREDICTIONS_FROZEN' or meta['views'] != list(VIEWS) or meta['per_receiver'] != 2000
                or meta['target_truth_read'] or meta['processing_route'] != 'full_native'):
            raise ValueError('Invalid historical frozen LoRa control')
        for rx in meta['receivers']:
            if rx in archives:
                raise ValueError('Duplicate historical LoRa receiver')
            archives[rx] = (part, meta['modes'])
    if set(archives) != set(TARGET):
        raise ValueError('All historical LoRa receivers must be present')
    predictions = {name: [[] for _ in VIEWS] for name in MODES}
    if previous is not None:
        previous = Path(previous)
        pmeta = previous_fit(previous, len(TARGET) * 2000, previous_source)
        if pmeta['receivers'] != cmeta['receivers'] or pmeta['per_receiver'] != cmeta['per_receiver']:
            raise ValueError('The 1,200-step LoRa population must match exactly')
        predictions[PREVIOUS] = [[] for _ in VIEWS]
    for rx in TARGET:
        part, modes = archives[rx]
        with np.load(part/(rx+'.npz'), allow_pickle=False) as archive:
            for i, view in enumerate(VIEWS):
                matrix = archive[view]
                if matrix.shape != (1, len(modes), 2000) or matrix.dtype != np.int16 or ((matrix < 0) | (matrix >= 10)).any():
                    raise ValueError('Invalid historical LoRa control array')
                predictions['direct'][i].append(matrix[0, modes.index('direct')].copy())
                predictions['real_gain'][i].append(matrix[0, modes.index('frequency_inphase_native')].copy())
                predictions['dura'][i].append(load_vector(base/'predictions'/f'{rx}__{view}__adapted_r69.npy', 2000, 10))
                predictions['candidate'][i].append(load_vector(candidate/'predictions'/f"{rx}__{view}__{cmeta['mode']}.npy", 2000, 10))
                if previous is not None:
                    path = previous / 'predictions' / f'{rx}__{view}__fusion.npy'
                    predictions[PREVIOUS][i].append(load_vector(path, 2000, 10))
    predictions = {mode: np.stack([np.concatenate(view) for view in views]) for mode, views in predictions.items()}
    if exclude_panel is not None:
        panel = read(Path(exclude_panel))
        index = np.asarray(panel['blind_order_indices'])
        count = panel['count']
        if (panel['status'] != 'FIXED_BEFORE_PREDICTION' or panel['dataset'] != 'lora'
                or panel['receiver'] not in TARGET or index.shape != (count,) or index.dtype.kind not in 'iu'
                or len(np.unique(index)) != count or ((index < 0) | (index >= 2000)).any()):
            raise ValueError('Invalid registered LoRa screen exclusion')
        keep = np.ones(len(TARGET) * 2000, dtype=bool)
        keep[TARGET.index(panel['receiver']) * 2000 + index] = False
    # The dataset truth archive is opened only after all formal arrays validate.
    labels = []
    with zipfile.ZipFile(Path(dataset)/'multiple_receiver_test.zip') as archive:
        for i, rx in enumerate(TARGET):
            with recording(archive, f'{rx}_test.h5', Path(output).parent) as capture:
                labels.append(label_ids(capture, 2000)[packet_indices(2000, i)])
    labels = np.concatenate(labels)
    receiver = np.repeat(np.asarray(TARGET), 2000)
    groups = {'receiver': receiver, 'transmitter': np.asarray(CLASSES)[labels]}
    result = summarize(predictions, labels, groups,
                       'Historical full benchmark, receivers, and prior goal development panels exposed; source archive supplies no per-packet date.')
    result['dataset'] = 'LoRa'; result['dura_identity'] = 'LoRa source-trained R69 adaptation, historical gate and half-dose'
    if exclude_panel is not None:
        result['development_panels_excluded'] = dict(count=count, receiver=panel['receiver'],
            **summarize({k:v[:,keep] for k,v in predictions.items()}, labels[keep], {k:v[keep] for k,v in groups.items()},
                        'The registered promotion screen was excluded. Historical benchmark exposure remains.'))
    write(Path(output), result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    wisig = sub.add_parser('wisig'); wisig.add_argument('--project', required=True); wisig.add_argument('--output', required=True)
    wisig.add_argument('--candidate-run', default='20261129-phase1-wisig-phasegain-formal-s2026114665-r01')
    lora = sub.add_parser('lora')
    for name in ('prediction-root', 'control-root', 'historical-root', 'dataset', 'output'):
        lora.add_argument('--'+name, required=True)
    args = vars(parser.parse_args()); action = args.pop('action')
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('Independent CPU-only truth-side scorer required')
    if action == 'wisig': score_wisig(**args)
    else: score_lora(**args)
