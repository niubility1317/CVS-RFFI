"""Recheck every active claim against template-specific genuine and impostor endpoints."""
import numpy as np
from . import admission, removal, spectral
from .portable import Membership as BaseMembership
from .spectral import SPACE, DEPTH, extract


VERSION = 'osr-template-endpoints-1'
ARMS = ('joint', 'event_odds', 'quartet', 'peak_event', 'effect_budget',
        'genuine_min', 'impostor_max', 'safe_midpoint')
PRIMARY = 'safe_midpoint'


def endpoints(held):
    n = held.shape[-1]
    if held.shape != (5*n, n) or not np.isfinite(held).all():
        raise ValueError('Expected five held rounds with every device')
    true = np.arange(5*n)[:, None] % n == np.arange(n)
    positive = np.where(true, held, np.inf).min(0)
    negative = np.where(true, -np.inf, held).max(0)
    midpoint = positive - .5*np.maximum(positive-negative, 0.)
    return np.column_stack((positive, negative, midpoint))


def recheck(h, counts, cuts, params):
    current = None
    for i, n in enumerate(counts):
        z = h[:, :n]
        current = removal.step(z, counts[:i+1], cuts[:i+1], params, current)
        who = z.argmax(1)
        threshold = params[f'edges_{n}'][who]
        claim = z[np.arange(len(z)), who, None] - threshold
        candidate = np.minimum(current[:, -1:], claim)
        if not i:
            prior = candidate
        else:
            start = counts[i-1]
            win = z[:, start:].max(1) - z[:, :start].max(1)
            prior = np.minimum(candidate, np.maximum(prior, win[:, None]))
    return np.column_stack((current[:, -1], prior))


class Endpoint(removal.Removal):
    version = VERSION

    @classmethod
    def register(cls, batch, previous=None, params=None):
        state = super().register(batch, previous, params)
        x = state.x
        held = np.concatenate([spectral.heads(x[:, i], np.delete(x, i, axis=1),
                                              state.params)[3] for i in range(5)])
        state.params = dict(state.params)
        state.params[f'edges_{len(x)}'] = endpoints(held)
        return state

    def margins(self, a, h):
        refs = admission.Admission.margins(self, a, h)[:, [0, 1, 2, 5]]
        return np.column_stack((refs, recheck(h, self.counts, self.cuts, self.params)))

    @classmethod
    def load(cls, path):
        state = super().load(path)
        with np.load(path, allow_pickle=False) as f:
            for n in state.counts:
                edges = f[f'edges_{n}']
                if edges.shape != (n, 3) or not np.isfinite(edges).all():
                    raise ValueError('Invalid template endpoints')
                state.params[f'edges_{n}'] = edges
        return state


class Membership(BaseMembership):
    space, version, depth, arms, primary, backend = SPACE, VERSION, DEPTH, ARMS, PRIMARY, Endpoint

    def identity_scores(self, h, arm):
        return h.reshape(2, -1)[int(ARMS.index(arm) >= 2)]
