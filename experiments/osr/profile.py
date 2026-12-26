"""Separate common response offsets from centered inter-anchor differences."""
import numpy as np
from . import relative, window
from .relative import extract, DEPTH, SPACE
from .portable import Membership as BaseMembership
from .response import optimize_pair


VERSION = 'osr-anchor-decomposition-1'
ARMS = ('quartet', 'peak_event', 'combined', 'combined_event',
        'level', 'level_event', 'shape', 'shape_event')
PRIMARY = 'shape_event'
D = len(relative.COLUMNS) + 1


def separate(z):
    # For K=4 this is the squared mean. For K=5 or 6 it is the expectation
    # of the four-anchor squared mean, not the square of the full-panel mean.
    mean_square, variance = np.split(z[..., 1:], 2, axis=-1)
    level = mean_square - .75 * variance
    return np.concatenate((z[..., :1], level, variance), axis=-1)


def source_fit(x, rx, day, y, table):
    if table.shape != (4, 139):
        raise ValueError('Frozen r35 profile comparison required')
    z = separate(relative.source_design(x, rx, day, y, table[0]))
    true = np.broadcast_to(np.array([True, False]), z.shape[:2])
    weight = np.full(true.shape, .5 / len(z))
    result = np.zeros_like(table)
    result[:2] = table[[0, 3]]
    info = {}
    for j, cols in enumerate((np.arange(D+1), np.r_[0, D+1:2*D+1]), 2):
        fit, info[ARMS[2*j]] = optimize_pair(z, cols, true, weight)
        result[j, :relative.WIDTH], result[j, -1] = fit[:-1], fit[-1]
    return dict(table=result), info


def heads(q, bank, params):
    w = params['table']
    h, probes, means = relative.observe(q, bank, w[0])
    z = relative.match_features(h, probes, means)
    combined = z @ w[1, :relative.WIDTH] + w[1, -1]
    ablation = separate(z) @ w[2:, :relative.WIDTH].T + w[2:, -1]
    if not np.isfinite(ablation).all() or not np.isfinite(combined).all():
        raise ValueError('Nonfinite profile evidence')
    return np.concatenate((h[None], combined[None], np.moveaxis(ablation, -1, 0)))


class Profile(window.Windows):
    depth, width, version = DEPTH, 139, VERSION
    predict = staticmethod(heads)


class Membership(BaseMembership):
    space, version, depth, arms, primary, backend = SPACE, VERSION, DEPTH, ARMS, PRIMARY, Profile

    def identity_scores(self, h, arm):
        return h.reshape(4, -1)[ARMS.index(arm)//2]
