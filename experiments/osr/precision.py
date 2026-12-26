"""Source-only whitening of per-device packet and date residuals in native PAMF blocks."""
from pathlib import Path
import numpy as np
from scipy.linalg import solve_triangular

from . import spectral, window
from .response import episodes, optimize_pair
from .portable import Membership as BaseMembership


VERSION = 'osr-date-precision-1'
SPACE = 'pamf-f0-2701-r69-stf-date-precision-v1'
DEPTH = 87
ARMS = ('quartet', 'peak_event', 'plain_dist', 'plain_event',
        'packet_dist', 'packet_event', 'day_dist', 'day_event')
PRIMARY = 'day_event'
NATIVE = np.r_[8:16, 29:37]


def noise(x, rx, day, y):
    """Decompose repeat and session variance with 24 repeats per balanced cell."""
    receivers = np.unique(rx)
    if (len(receivers) not in (3, 4) or not set(receivers) <= {1, 3, 4, 6}
            or set(day) != {1, 2, 3} or set(y) != set(range(6)) or len(x) != 432*len(receivers)):
        raise ValueError('Only balanced source receivers may estimate the metric')
    cells = [np.flatnonzero((rx == r) & (y == c) & (day == d))
             for r in receivers for c in range(6) for d in (1, 2, 3)]
    if any(len(ix) != 24 for ix in cells):
        raise ValueError('Incomplete source cell')
    rows = x[np.stack(cells)].astype(float)
    means = rows.mean(axis=1)
    residual = (rows - means[:, None]).reshape(len(x), -1)
    profile = means.reshape(-1, 3, x.shape[-1])
    drift = (profile - profile.mean(1, keepdims=True)).reshape(means.shape)
    within = residual.T @ residual / (len(cells)*23)
    between = drift.T @ drift / (len(profile)*2)
    return within, (23/24)*within + between


def factor(cov):
    active = np.count_nonzero(cov.diagonal() > 0)
    trace = np.trace(cov)
    if not active or not np.isfinite(trace) or trace <= 0:
        raise ValueError('Missing source variation')
    eye = np.eye(len(cov))
    chol = np.linalg.cholesky(eye + (active/trace)*cov)
    return solve_triangular(chol, eye, lower=True).T


def learn(x, rx, day, y):
    maps = np.empty((2, len(NATIVE), 320, 320), np.float32)
    trace = []
    for j, view in enumerate(NATIVE):
        pair = noise(x[:, view], rx, day, y)
        maps[:, j] = np.stack([factor(c) for c in pair])
        trace.append([float(np.trace(c)) for c in pair])
    return maps, trace


def apply(x, maps):
    # Every row is processed on its own. No centering on deployment queries.
    inputs = x[:, NATIVE].transpose(1, 0, 2)
    parts = [(inputs @ matrix).transpose(1, 0, 2) for matrix in maps]
    return np.concatenate([x, *parts], axis=1).astype(np.float32)


def fit_space(x, rx, day, y, folder):
    if len(x) != 1728 or set(rx) != {1, 3, 4, 6}:
        raise ValueError('Wrong receiver folds')
    out = np.empty((len(x), DEPTH, 320), np.float32)
    for held in np.unique(rx):
        train = rx != held
        maps, _ = learn(x[train], rx[train], day[train], y[train])
        out[~train] = apply(x[~train], maps)
    maps, trace = learn(x, rx, day, y)
    with (folder/'metric.npz').open('xb') as f:
        np.savez_compressed(f, space=SPACE, maps=maps)
    return out, dict(training_receivers=[1, 3, 4, 6], crossfit=4, trace=trace,
                     trace_columns=['repeat', 'repeat_with_day'], rows=len(x))


class Extract:
    def __init__(self, folder):
        with np.load(Path(folder)/'metric.npz', allow_pickle=False) as f:
            self.maps = f['maps']
            if (str(f['space']) != SPACE or self.maps.shape != (2, 16, 320, 320)
                    or not np.isfinite(self.maps).all()):
                raise ValueError('Invalid source metric')

    def __call__(self, raw, restored, encoder):
        return apply(spectral.extract(raw, restored, encoder), self.maps)


def measurements(q, x):
    plain, gaps = spectral.measurements(q[:, :55], x[:, :, :55])
    ix = np.r_[NATIVE, 55:87]
    a, b = q[:, ix].astype(float), x[:, :, ix].astype(float)
    dot = np.einsum('nvd,ckvd->nckv', a, b, optimize=True)
    aa = (a*a).sum(-1)[:, None, None, :]
    bb = (b*b).sum(-1)[None]
    d = np.maximum(aa+bb-2*dot, 0.)
    mean = d.mean(2)
    scatter = ((b-b.mean(1, keepdims=True))**2).sum(-1).mean(1)
    value = np.stack((mean, d.min(2), mean/(.03+scatter)), axis=-1)
    return np.concatenate((plain, value.reshape(len(q), len(x), 144)), axis=2), gaps


def source_fit(x, rx, day, y, table):
    if table.shape != (4, 139):
        raise ValueError('Expected frozen quartet')
    z, target, _ = episodes(x, rx, day, y, measure=measurements)
    true = target[:, None] == np.arange(6)
    weight = np.where(true, .5, .1)/len(target)
    result = np.zeros((4, 283))
    result[0, :138], result[0, -1] = table[3, :138], table[3, -1]
    info = {}
    for i in range(3):
        cols = np.r_[0:138, 138+48*i:186+48*i]
        result[i+1], info[ARMS[2*i+2]] = optimize_pair(z, cols, true, weight)
    return dict(table=result), info


def heads(q, x, params):
    z, _ = measurements(q, x)
    w = params['table']
    s = z @ w[:, :-1].T + w[:, -1]
    if not np.isfinite(s).all():
        raise ValueError('Invalid metric score')
    return np.moveaxis(s, -1, 0)


class Precision(window.Windows):
    depth, width, version = DEPTH, 283, VERSION
    predict = staticmethod(heads)


class Membership(BaseMembership):
    space, version, depth, arms, primary, backend = SPACE, VERSION, DEPTH, ARMS, PRIMARY, Precision

    def identity_scores(self, h, arm):
        return h.reshape(4, -1)[ARMS.index(arm)//2]
