"""Score the frozen seven-view LoRa benchmark sample independently on CPU."""

import argparse
from pathlib import Path
import zipfile

import numpy as np

from experiments.cric_dura_comparison.evaluation import metrics
from experiments.cric_dura_comparison.io import read, write

from .data import CLASSES, TARGET, VIEWS, label_ids, packet_indices, recording
from .full_packet_data import LIMIT
from .w24_formal_score import paired
from .w24_observation_anchor_run import PAIRED_RUN, PEER_RUN, PER_RX, RUN, TARGET_MODES, TARGET_SEED, positions


def load_prediction(root):
    state = read(root / 'target-predictions.json')
    expected = dict(status='PREDICTIONS_FROZEN', receivers=list(TARGET), views=list(VIEWS),
                    modes=list(TARGET_MODES), per_receiver=PER_RX, population_per_receiver=LIMIT,
                    sample_seed=TARGET_SEED, truth_reads=0)
    if state.get('run_id') not in (RUN, PAIRED_RUN, PEER_RUN) or any(state.get(k) != v for k, v in expected.items()):
        raise ValueError('Complete registered target prediction metadata is required before truth access')
    activity = np.asarray(state['activity'])
    with np.load(root / 'target-predictions.npz', allow_pickle=False) as archive:
        decisions, selected = archive['decisions'].copy(), archive['positions'].copy()
    if (decisions.shape != (len(TARGET), len(VIEWS), len(TARGET_MODES), PER_RX)
            or decisions.dtype != np.int16 or np.any((decisions < 0) | (decisions >= len(CLASSES)))
            or selected.shape != (len(TARGET), PER_RX) or selected.dtype.kind not in 'iu'
            or not all(np.array_equal(row, positions(i, LIMIT)) for i, row in enumerate(selected))
            or activity.shape != (len(TARGET), len(VIEWS)) or activity.dtype.kind not in 'iu'
            or np.any((activity < 0) | (activity > PER_RX))
            or np.any((decisions[:, :, 1:] != decisions[:, :, :1]).sum(-1) > activity[:, :, None])):
        raise ValueError('Incomplete target predictions, physical IDs, or pass-through coverage')
    return decisions, selected, activity, state['run_id']


def score(root, truth_archive):
    decisions, selected, activity, run = load_prediction(root)
    truth = []
    with zipfile.ZipFile(truth_archive) as handle:
        for i, rx in enumerate(TARGET):
            with recording(handle, f'{rx}_test.h5', root) as capture:
                truth.append(label_ids(capture, LIMIT)[packet_indices(LIMIT, i)[selected[i]]])
    truth = np.stack(truth)
    label = truth.ravel()
    hits = decisions == truth[:, None, None, :]
    modes = {}
    for i, mode in enumerate(TARGET_MODES):
        scenes = {}
        for j, scene in enumerate(VIEWS):
            view = decisions[:, j, i, :].ravel()
            summary = metrics(label, view, len(CLASSES))
            summary['correct'] = int(hits[:, j, i, :].sum())
            summary['by_receiver'] = dict(zip(TARGET, hits[:, j, i, :].sum(-1).tolist(), strict=True))
            summary['by_tx'] = {str(tx): dict(count=int((label == k).sum()), correct=int(((label == k) & (view == k)).sum()))
                                for k, tx in enumerate(CLASSES)}
            scenes[scene] = summary
        modes[mode] = dict(by_scene=scenes, six_correct=int(hits[:, 1:, i, :].sum()))
    seed = 2026092702
    comparisons = {}
    for i, j in ((1, 0), (2, 0), (2, 1)):
        delta = hits[:, :, i, :].astype(np.int16) - hits[:, :, j, :]
        comparisons[f'{TARGET_MODES[i]}_vs_{TARGET_MODES[j]}'] = paired(delta[:, :, None, :], (seed,))[str(seed)]
    write(root / 'target-scores.json', dict(status='ANALYZED', run_id=run, truth_last=True,
          per_receiver=PER_RX, n_physical=int(truth.size), model_seed=seed, scores=modes,
          contrasts=comparisons, active_by_scene=dict(zip(VIEWS, activity.sum(0).tolist(), strict=True))))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('truth_archive', type=Path)
    args = parser.parse_args()
    score(args.root, args.truth_archive)
