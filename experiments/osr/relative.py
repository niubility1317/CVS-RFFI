"""Verify an identity by its pattern of responses to a separate panel of anchors."""
import numpy as np

from . import spectral, window
from .portable import Membership as BaseMembership
from .response import optimize_pair
from .spectral import extract, DEPTH, SPACE


VERSION = 'osr-relative-panel-1'
ARMS = ('quartet', 'peak_event', 'direct', 'direct_event',
        'relational', 'relation_event', 'combined', 'combined_event')
PRIMARY = 'combined_event'
# Six original anchors, two paths of 16 PAMF means and median log-frequency gap,
# twelve spectral similarities and the frozen scalar matcher.
PANEL = 6
COLUMNS = np.r_[0:16, 50, 51:67, 101, 104:138:3]
WIDTH = 1 + 2*(len(COLUMNS)+1)


def responses(q, x, base):
    z = spectral.measurements(q, x)[0]
    h = z @ base[:138] + base[-1]
    return h, np.concatenate((z[:, :PANEL, COLUMNS], h[:, :PANEL, None]), axis=2)


def observe(q, bank, base):
    if len(bank) < PANEL or bank.shape[1] not in (4, 5):
        raise ValueError('Need the six original anchor devices with four or five records')
    h, probes = responses(q, bank, base)
    classes, count = bank.shape[:2]
    _, support = responses(bank.reshape(-1, DEPTH, 320), bank[:PANEL], base)
    means = support.reshape(classes, count, PANEL, -1).mean(1)
    return h, probes, means


def distances(probes, target):
    delta = probes - target
    # Both quantities are unbiased over a uniformly sampled panel subset of size >= 2.
    return np.concatenate((np.mean(delta*delta, axis=-2), np.var(delta, axis=-2, ddof=1)), axis=-1)


def match_features(h, probes, means):
    out = np.empty((*h.shape, WIDTH))
    out[:, :, 0] = h
    for j, target in enumerate(means):
        keep = np.arange(PANEL) != j
        out[:, j, 1:] = distances(probes[:, keep], target[keep])
    return out


def training_pairs(h, probes, means, y):
    """Use precisely the same four unrelated anchors for each true/false comparison."""
    groups = []
    for i in range(PANEL):
        ix = y == i
        for j in range(PANEL):
            if i == j:
                continue
            keep = (np.arange(PANEL) != i) & (np.arange(PANEL) != j)
            scores = h[ix][:, [i, j], None]
            delta = distances(probes[ix][:, None, keep, :], means[None, [i, j]][:, :, keep, :])
            groups.append(np.concatenate((scores, delta), axis=-1))
    return np.concatenate(groups)


def source_design(x, rx, day, y, base):
    if (base.shape != (139,) or len(rx) != 1728 or set(rx) != {1, 3, 4, 6}
            or set(day) != {1, 2, 3} or set(y) != set(range(PANEL))):
        raise ValueError('Wrong source bank or table')
    cases = []
    for r in np.unique(rx):
        for d in np.unique(day):
            ref = [np.flatnonzero((rx == r) & (day == d) & (y == j)) for j in range(PANEL)]
            q = np.flatnonzero((rx == r) & (day != d))
            if any(len(idx) != 24 for idx in ref) or len(q) != 288:
                raise ValueError('Unbalanced source anchor episodes')
            for offset in (0, 5):
                bank = x[np.stack(ref)[:, offset:offset+5]]
                cases.append(training_pairs(*observe(x[q], bank, base), y[q]))
    z = np.concatenate(cases)
    if z.shape != (6912*5, 2, WIDTH) or not np.isfinite(z).all():
        raise ValueError('Incomplete source trials')
    return z


def source_fit(x, rx, day, y, table):
    if table.shape != (4, 139):
        raise ValueError('Wrong quartet table')
    z = source_design(x, rx, day, y, table[3])
    true = np.broadcast_to(np.array([True, False]), z.shape[:2])
    weight = np.full(true.shape, .5/len(z))
    result = np.zeros((4, 139))
    result[0] = table[3]
    info = {}
    for j, ix in enumerate((np.array([0]), np.arange(1, WIDTH), np.arange(WIDTH)), 1):
        fitted, info[ARMS[2*j]] = optimize_pair(z, ix, true, weight)
        result[j, :WIDTH], result[j, -1] = fitted[:-1], fitted[-1]
    return dict(table=result), info


def heads(q, bank, params):
    table = params['table']
    h, probes, means = observe(q, bank, table[0])
    z = match_features(h, probes, means)
    extra = z @ table[1:, :WIDTH].T + table[1:, -1]
    if not np.isfinite(extra).all():
        raise ValueError('Invalid relative score')
    return np.concatenate((h[None], np.moveaxis(extra, -1, 0)))


class Relative(window.Windows):
    depth, width, version = DEPTH, 139, VERSION
    predict = staticmethod(heads)


class Membership(BaseMembership):
    space, version, depth, arms, primary, backend = SPACE, VERSION, DEPTH, ARMS, PRIMARY, Relative

    def identity_scores(self, h, arm):
        return h.reshape(4, -1)[ARMS.index(arm)//2]
