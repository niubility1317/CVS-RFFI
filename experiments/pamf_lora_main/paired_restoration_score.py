"""Independent truth-last scoring of one frozen same-dataset method."""

import argparse
import os
from pathlib import Path
import zipfile

import numpy as np

from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main.data import CLASSES, TARGET, label_ids, packet_indices, recording
from experiments.pamf_lora_main.dura_real_gain_formal_score import VIEWS, load_vector, bootstrap_interval


def summarize(predictions, labels, groups, classes):
    if predictions.shape != (len(VIEWS), len(labels)):
        raise ValueError('Prediction and truth physical populations differ')
    correct = predictions == labels[None, :]
    accuracy = correct.mean(1)
    per_class = []
    for index in range(classes):
        truth = labels == index
        row = []
        for estimate in predictions:
            chosen = estimate == index
            tp = int((truth & chosen).sum())
            denom = int(truth.sum()) + int(chosen.sum())
            row.append(0. if denom == 0 else 2 * tp / denom)
        per_class.append(row)
    by_group = {}
    for name, values in groups.items():
        by_group[name] = {}
        for group in np.unique(values):
            mask = values == group
            hits = correct[:, mask].sum(1)
            by_group[name][str(group)] = dict(count=int(mask.sum()),
                correct=dict(zip(VIEWS, hits.tolist(), strict=True)),
                six_correct=int(hits[1:].sum()))
    return dict(status='ANALYZED', truth_last=True, n_physical=len(labels),
                accuracy=dict(zip(VIEWS, accuracy.tolist(), strict=True)),
                six_accuracy=float(accuracy[1:].mean()),
                macro_f1=dict(zip(VIEWS, np.asarray(per_class).mean(0).tolist(), strict=True)),
                groups=by_group)


def frozen_predictions(folder, dataset, method):
    root = Path(folder)
    meta = read(root / 'predictions-frozen.json')
    expected = (meta.get('status'), meta.get('dataset'), meta.get('method'),
                meta.get('views'), meta.get('target_truth_read'))
    if expected != ('PREDICTIONS_FROZEN', dataset, method, list(VIEWS), False):
        raise ValueError('Matching seven-view truth-blind frozen predictions required')
    if dataset == 'lora':
        if (meta.get('count'), meta.get('receivers'), meta.get('per_receiver')) != (
                2000 * len(TARGET), list(TARGET), 2000):
            raise ValueError('LoRa receiver coverage differs')
        predictions = np.stack([np.concatenate([
            load_vector(root / f'{rx}__{view}__{method}.npy', 2000, 10) for rx in TARGET])
            for view in VIEWS])
        return predictions, None
    if dataset != 'wisig' or meta.get('count') != 168000:
        raise ValueError('Unexpected WiSig count or dataset')
    ids = np.load(root / 'physical_ids.npy', allow_pickle=False)
    if ids.shape != (168000,) or len(np.unique(ids)) != 168000:
        raise ValueError('WiSig physical IDs differ')
    return np.stack([load_vector(root / f'{view}.prediction.npy', 168000, 6) for view in VIEWS]), ids


def truth_for(dataset, ids, truth_root, scratch):
    if dataset == 'wisig':
        truth = read(Path(truth_root) / 'truth.json')
        rows = [truth[str(x)] for x in ids]
        labels = np.asarray([r['label'] for r in rows], dtype=np.int16)
        groups = {k: np.asarray([r[k] for r in rows]) for k in ('receiver', 'label', 'day')}
        classes = 6
    else:
        with zipfile.ZipFile(Path(truth_root) / 'multiple_receiver_test.zip') as archive:
            labels = []
            for i, receiver in enumerate(TARGET):
                with recording(archive, f'{receiver}_test.h5', Path(scratch)) as capture:
                    labels.append(label_ids(capture, 2000)[packet_indices(2000, i)])
        labels = np.concatenate(labels)
        groups = {'receiver': np.repeat(np.asarray(TARGET), 2000),
                  'transmitter': np.asarray(CLASSES)[labels]}
        classes = 10
    return labels, groups, classes


def score(folder, dataset, method, truth_root, output):
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('The scorer must run independently on CPU')
    predictions, ids = frozen_predictions(folder, dataset, method)
    # No truth is opened until all seven arrays and identities validate.
    labels, groups, classes = truth_for(dataset, ids, truth_root, Path(output).parent)
    result = summarize(predictions, labels, groups, classes)
    result.update(dataset=dataset, method=method,
                  exposure='Historical full benchmark previously exposed.')
    write(Path(output), result)
    print('PAIRED_SCORE_COMPLETE', dataset, method, flush=True)


def compare(root, dataset, truth_root, output):
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('The comparison must run independently on CPU')
    folder = Path(root)
    arrays, canonical = {}, None
    for name in ('dura', 'physical', 'gain', 'fusion'):
        arrays[name], ids = frozen_predictions(folder / (name + '-predictions'), dataset, name)
        if ids is not None:
            if canonical is not None and not np.array_equal(canonical, ids):
                raise ValueError('Paired WiSig physical IDs differ')
            canonical = ids
    # All candidate predictions validate before this comparison opens truth.
    labels, groups, _ = truth_for(dataset, canonical, truth_root, Path(output).parent)
    receiver = groups['receiver']
    rng = np.random.default_rng(2026114681)
    hits = {key: value == labels[None, :] for key, value in arrays.items()}
    paired = {}
    for baseline in ('dura', 'physical', 'gain'):
        delta = hits['fusion'].astype(np.int8) - hits[baseline].astype(np.int8)
        paired[baseline] = {}
        for i, name in enumerate((*VIEWS, 'six_scene')):
            block = delta[i:i+1] if i < len(VIEWS) else delta[1:]
            denom = len(labels) * (1 if i < len(VIEWS) else 6)
            interval = bootstrap_interval(block.sum(0, dtype=np.int16), receiver, rng)
            paired[baseline][name] = dict(repaired=int((block > 0).sum()),
                harmed=int((block < 0).sum()), net=int(block.sum()),
                difference_pp=float(100 * block.sum() / denom),
                ci95_difference_pp=[100 * x / denom for x in interval])
    write(Path(output), dict(status='ANALYZED', dataset=dataset, truth_last=True,
                             n_physical=len(labels), paired=paired))
    print('PAIRED_COMPARISON_COMPLETE', dataset, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('folder', 'dataset', 'method', 'truth-root', 'output'):
        parser.add_argument('--' + key, required=True)
    score(**vars(parser.parse_args()))
