"""Standalone membership from a single complex packet. No waveform or class vocabulary."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np


VERSION = 'osr-frame-1'
FEATURES = ('power', 'difference', 'centered')
RULES = ('fixed', 'global', 'scaled', 'guarded')
ARMS = tuple(f'{feature}_{rule}' for feature in FEATURES for rule in RULES)
PRIMARY = 'centered_guarded'


def feature(x):
    """63 half-overlap frames at either supported length, no packet-batch statistics."""
    x = np.asarray(x)
    if x.ndim != 2 or not np.iscomplexobj(x) or x.shape[1] < 256 or x.shape[1] % 64:
        raise ValueError('Expected a complex packet matrix with length divisible by 64')
    width = x.shape[1]//32
    if not np.isfinite(x).all() or (abs(x).max(axis=1) == 0).any():
        raise ValueError('Missing IQ')
    win = np.hanning(width+1)[:-1]
    frame = np.lib.stride_tricks.sliding_window_view(x, width, axis=1)[:, ::width//2]
    p = abs(np.fft.fft(frame*win, axis=2))**2
    power = np.log(1e-5 + p/p.mean(axis=(1, 2), keepdims=True))
    deriv = np.diff(power, axis=1, prepend=power[:, :1])
    z = np.stack((power, deriv, power-power.mean(axis=1, keepdims=True)), axis=1)
    return z.reshape(len(x), len(FEATURES), -1).astype('f')


def templates(x):
    # x: classes, shots, features, samples. Within-device variance is unbiased.
    center = x.mean(1)
    var = x.var(axis=1, ddof=1).mean(-1)
    scale = .5*(var+np.median(var, axis=0, keepdims=True))
    return center, np.maximum(scale, 1e-12)


def distances(x, mu, k):
    # Equal to direct residual energy divided by 1+1/k under independent samples.
    xx = np.mean(x*x, -1)
    mm = np.mean(mu*mu, -1)
    cross = np.matmul(x.transpose(1, 0, 2), mu.transpose(1, 2, 0)).transpose(1, 2, 0)
    return np.maximum(xx[:, None]+mm-2*cross/x.shape[-1], 0.)/(1.+1./k)


@dataclass(frozen=True)
class State:
    names: tuple
    ids: tuple
    length: int
    x: np.ndarray
    sizes: tuple
    cuts: np.ndarray
    scales: np.ndarray

    def save(self, path):
        with Path(path).open('xb') as f:
            np.savez(f, version=VERSION, **vars(self))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as f:
            if str(f['version']) != VERSION:
                raise ValueError('Wrong verifier')
            return cls(tuple(f['names'].tolist()), tuple(f['ids'].tolist()), int(f['length']),
                       f['x'], tuple(f['sizes'].tolist()), f['cuts'], f['scales'])

    def scores(self, z):
        mu = self.x.astype(float).mean(1)
        d = distances(z.astype(float), mu, self.x.shape[1])
        first = self.cuts[0, 0]-d.min(1)
        pooled = self.cuts[-1, 0]-d.min(1)
        last = 0
        for i, n in enumerate(self.sizes):
            scaled = d[:, :n]/self.scales[i, :n]
            current = self.cuts[i, 1]-scaled.min(1)
            if i == 0:
                guarded = current
            else:
                permit = self.cuts[i, 2]-scaled[:, last:].min(1)
                guarded = np.minimum(current, np.maximum(guarded, permit))
            last = n
        return np.stack((first, pooled, current, guarded), axis=-1).reshape(len(z), -1)

    def verify_one(self, packet, arm=PRIMARY):
        if np.shape(packet) != (self.length,):
            raise ValueError('Wrong sampling layout')
        margin = float(self.scores(feature(np.asarray(packet)[None]))[0, ARMS.index(arm)])
        return dict(accepted=margin>=0, margin=margin, version=VERSION, arm=arm)


def register(names, ids, iq, previous=None):
    """Register only the new batch. Leave one packet per device out of each calibration fold."""
    if previous is not None and type(previous) is not State:
        raise ValueError('Do not mix verifier versions')
    return _register(names, ids, iq, previous, feature)


def _register(names, ids, iq, previous, extract):
    names, ids, iq = tuple(names), tuple(ids), np.asarray(iq)
    if iq.ndim != 3 or iq.shape[:2] != (len(names), 5) or not names or len(ids)!=5*len(names):
        raise ValueError('Expected five packets per new device')
    width = iq.shape[-1]
    x = extract(iq.reshape(-1, width)).reshape(len(names), 5, len(FEATURES), -1)
    sizes = ()
    if previous is not None:
        if previous.length != width:
            raise ValueError('Do not mix sampling layouts')
        names, ids = previous.names+names, previous.ids+ids
        x = np.concatenate((previous.x, x), axis=0)
        sizes = previous.sizes
    n = len(names)
    if n < 2 or len(set(names))!=n or len(set(ids))!=len(ids):
        raise ValueError('Need distinct devices and physical packets')
    z = x.astype(float)
    raw, scaled = [], []
    index = np.arange(n)
    for j in range(5):
        mu, scale = templates(np.delete(z, j, axis=1))
        own = distances(z[:, j], mu, 4)[index, index]
        raw.append(own)
        scaled.append(own/scale)
    cut = np.zeros((len(sizes)+1, 3, len(FEATURES)))
    cut[-1, :2] = np.quantile(np.stack((raw, scaled)), .95, axis=(1, 2))
    scales = np.zeros((len(sizes)+1, n, len(FEATURES)))
    mu, scales[-1] = templates(z)
    if sizes:
        nc = sizes[-1]
        cut[:-1] = previous.cuts
        scales[:-1, :nc] = previous.scales
        # All old supports are impostors to the arriving batch. Strict cutoff handles ties.
        dist = distances(z[:nc].reshape(5*nc, len(FEATURES), -1), mu[nc:], 5)
        impostors = (dist/scales[-1, nc:]).min(1)
        budget = (nc*5)//50
        cut[-1, 2] = np.nextafter(np.sort(impostors, axis=0)[budget], -np.inf)
    return State(names, ids, width, x, sizes+(n,), cut, scales)
