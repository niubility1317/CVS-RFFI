"""Paired seven-view readouts, stratified bootstrap and subgroup reporting."""
import numpy as np

from experiments.cric_dura_comparison.evaluation import VIEWS


def _readout(hits, modes):
    views, _, count = hits.shape
    if views != len(VIEWS) or count == 0:
        raise ValueError('Seven nonempty views required')
    readouts = {}
    for i, name in enumerate(modes):
        correct = hits[:, i].sum(-1)
        readouts[name] = {view: dict(correct=int(correct[j]), count=count,
                                     accuracy_percent=100.*float(correct[j])/count)
                          for j, view in enumerate(VIEWS)}
        readouts[name]['six_scene_accuracy_percent'] = 100.*float(correct[1:].sum())/(6*count)
    paired = {}
    candidate = hits[:, -1]
    for i, name in enumerate(modes[:-1]):
        reference = hits[:, i]
        repaired = (candidate & ~reference).sum(-1)
        harmed = (~candidate & reference).sum(-1)
        pairs = {view: dict(repaired=int(repaired[j]), harmed=int(harmed[j]),
                            net=int(repaired[j]-harmed[j]), difference_pp=100.*float(repaired[j]-harmed[j])/count)
                 for j, view in enumerate(VIEWS)}
        pairs['six_scene'] = dict(repaired=int(repaired[1:].sum()), harmed=int(harmed[1:].sum()),
            net=int(repaired[1:].sum()-harmed[1:].sum()),
            difference_pp=100.*float(repaired[1:].sum()-harmed[1:].sum())/(6*count))
        paired[name] = pairs
    return dict(count=count, readouts=readouts, paired=paired)


def _bootstrap(hits, receivers, modes, draws, seed):
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(receivers == receiver) for receiver in np.unique(receivers)]
    count = len(receivers)
    delta = hits[:, -1:, :].astype(np.int8) - hits[:, :-1, :].astype(np.int8)
    samples = np.empty((draws, len(VIEWS)+1, len(modes)-1), np.float64)
    for i in range(draws):
        index = np.concatenate([rng.choice(group, size=len(group), replace=True) for group in groups])
        scene_counts = delta[:, :, index].sum(-1)
        samples[i, :len(VIEWS)] = 100.*scene_counts/count
        samples[i, -1] = 100.*scene_counts[1:].sum(0)/((len(VIEWS)-1)*count)
    quantiles = np.quantile(samples, (.025, .975), axis=0)
    return {mode: {view: quantiles[:, j, i].tolist() for j, view in enumerate((*VIEWS, 'six_scene'))}
            for i, mode in enumerate(modes[:-1])}


def summarize(predictions, labels, receivers, days, modes, *, draws=1000, seed=2026112981):
    n = len(labels)
    if (predictions.shape != (len(VIEWS), len(modes), n) or n == 0 or
            receivers.shape != (n,) or days.shape != (n,) or draws < 1):
        raise ValueError('Matching nonempty paired seven-view data required')
    hits = predictions == labels[None, None, :]
    result = {'overall': _readout(hits, modes)}
    result['overall']['paired_ci95_pp'] = _bootstrap(hits, receivers, modes, draws, seed)
    for title, values in (('by_receiver', receivers), ('by_transmitter', labels), ('by_day', days)):
        result[title] = {str(value): _readout(hits[:, :, values == value], modes) for value in np.unique(values)}
    result['bootstrap'] = dict(draws=draws, seed=seed, unit='physical packet', stratified_by='receiver',
                               same_packet_across_views=True, interval='percentile 95%')
    return result
