"""Within-packet enrollment advantage, calibrated using old and new support folds."""
from dataclasses import dataclass, fields
from functools import cached_property
from pathlib import Path

import numpy as np

from . import frames

VERSION = 'osr-frame-2'
RULES = ('scaled', 'guarded', 'relative', 'balanced')
ARMS = tuple(f'{f}_{r}' for f in frames.FEATURES for r in RULES)
PRIMARY = 'centered_balanced'


def advantage(d, old):
    """Difference of nearest mean squared residuals cancels the shared probe energy."""
    return d[:, :old].min(1) - d[:, old:].min(1)


def limits(x, nc):
    n = len(x)
    idx = np.arange(nc)
    folds = []
    for j in range(5):
        mu = np.delete(x, j, axis=1).mean(axis=1)
        d = frames.distances(x[:, j], mu, 4)
        d[idx, idx] = np.inf
        # Old inputs emulate unknowns by deleting their own device.
        folds.append(advantage(d, nc))
    values = np.stack(folds)
    old, fresh = values[:, :nc].reshape(-1, 3), values[:, nc:].reshape(-1, 3)
    budget = len(old)//50
    strict = np.nextafter(np.sort(old, axis=0)[-1-budget], np.inf)
    lower = np.quantile(fresh, .10, axis=0)
    middle = np.maximum(0., .5*(strict+lower))
    return np.stack((strict, middle, lower))


@dataclass(frozen=True)
class State(frames.State):
    limits: np.ndarray

    def save(self, path):
        with Path(path).open('xb') as f:
            np.savez(f, version=VERSION, **{k.name:getattr(self,k.name) for k in fields(self)})

    @classmethod
    def load(cls, path):
        with np.load(path,allow_pickle=False) as f:
            if str(f['version']) != VERSION:
                raise ValueError('Wrong verifier')
            return cls(tuple(f['names'].tolist()), tuple(f['ids'].tolist()), int(f['length']),
                       f['x'],tuple(f['sizes'].tolist()),f['cuts'],f['scales'],f['limits'])

    @cached_property
    def centers(self):
        return self.x.astype(float).mean(1)

    def scores(self, z):
        d = frames.distances(z.astype(float), self.centers, 5)
        last = 0
        for i,n in enumerate(self.sizes):
            scaled = d[:, :n]/self.scales[i, :n]
            current = self.cuts[i, 1]-scaled.min(1)
            if i==0:
                guarded = relative = balanced = current
            else:
                def replay(previous, permit):
                    return np.minimum(current, np.maximum(previous, permit))
                guarded = replay(guarded, self.cuts[i, 2]-scaled[:, last:].min(1))
                delta = advantage(d[:, :n], last)
                norm = np.maximum(self.cuts[i, 0], 1e-12)
                relative = replay(relative, (delta-self.limits[i, 0])/norm)
                balanced = replay(balanced, (delta-self.limits[i, 1])/norm)
            last = n
        return np.stack((current, guarded, relative, balanced), axis=-1).reshape(len(z), -1)

    def verify_one(self, packet, arm=PRIMARY):
        if np.shape(packet)!=(self.length,):
            raise ValueError('Wrong sampling layout')
        margin = float(self.scores(frames.feature(np.asarray(packet)[None]))[0, ARMS.index(arm)])
        return dict(accepted=margin>=0,margin=margin,version=VERSION,arm=arm)


def register(names, ids, iq, previous=None):
    if previous is not None and type(previous) is not State:
        raise ValueError('Rebuild from supports when changing versions')
    s = frames._register(names, ids, iq, previous, frames.feature)
    t = np.zeros((len(s.sizes), 3, len(frames.FEATURES)))
    if previous is not None:
        t[:-1] = previous.limits
        t[-1] = limits(s.x.astype(float), len(previous.names))
    return State(**vars(s), limits=t)
