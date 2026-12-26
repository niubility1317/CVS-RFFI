"""Counterfactual enrollment orders. Only names already registered at the current step participate."""
import numpy as np

from . import admission, spectral, transition
from .portable import Membership as BaseMembership
from .spectral import SPACE, DEPTH, extract


VERSION = 'osr-balanced-order-1'
ARMS = ('joint', 'event_odds', 'quartet', 'peak_event', 'reverse_new', 'rotate_new',
        'rotate_all', 'protected')
PRIMARY = 'protected'


def arrangements(counts):
    first, n = counts[0], counts[-1]
    base = np.arange(n)
    tail = base[first:]
    reverse = np.r_[base[:first], tail[::-1]]
    later = [np.r_[base[:first], np.roll(tail, j)] for j in range(max(len(tail), 1))]
    all_devices = [np.roll(base, j) for j in range(n)] if first != n else [base]
    return np.stack([reverse, *later, *all_devices])


def fit_orders(held, counts, orders):
    """Reindex both probes and their templates and recompute every hypothetical prefix."""
    n = counts[-1]
    trials = held.reshape(5, n, n)
    all_cuts = []
    for order in orders:
        cuts = np.empty((len(counts), 3, 11))
        for j, size in enumerate(counts):
            sel = order[:size]
            v = trials[:, sel][:, :, sel].reshape(5*size, size)
            threshold = np.quantile(transition.pool(v), .05)
            cuts[j] = 0.
            cuts[j, 1, 0] = threshold
            cuts[j, 2] = admission.fit_entry(v, v, counts[:j], cuts[:j], threshold)[0]
        all_cuts.append(cuts)
    return np.stack(all_cuts)


def votes(h, counts, params):
    n = counts[-1]
    order, cuts = params[f'orders_{n}'], params[f'boundary_{n}']
    results = []
    for ix, boundary in zip(order, cuts, strict=True):
        z = h[:, ix]
        results.append(admission.history(z, z, counts, boundary)[:, 1])
    matrix = np.column_stack(results)
    split = 1 + max(n-counts[0], 1)
    return np.column_stack((matrix[:, 0], np.median(matrix[:, 1:split], axis=1),
                            np.median(matrix[:, split:], axis=1)))


class Order(admission.Admission):
    @classmethod
    def register(cls, batch, previous=None, params=None):
        base = super().register(batch, previous, params)
        x, counts = base.x, base.counts
        held = np.concatenate([spectral.heads(x[:, i], np.delete(x, i, axis=1),
                                              base.params)[3] for i in range(5)])
        orders = arrangements(counts)
        base.params = dict(base.params)
        base.params[f'orders_{len(x)}'] = orders
        base.params[f'boundary_{len(x)}'] = fit_orders(held, counts, orders)
        return base

    def margins(self, a, h):
        refs = super().margins(a, h)[:, [0, 1, 2, 5]]
        for i, n in enumerate(self.counts):
            current = h[:, :n]
            candidate = votes(current, self.counts[:i+1], self.params)
            global_score = transition.pool(current)-self.cuts[i, 1, 0]
            candidate = np.minimum(candidate, global_score[:, None])
            if not i:
                protected = candidate[:, 2]
            else:
                split = self.counts[i-1]
                win = current[:, split:].max(1) - current[:, :split].max(1)
                protected = np.minimum(candidate[:, 2], np.maximum(protected, win))
        return np.column_stack((refs, candidate, protected))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as f:
            counts = f['counts'].tolist()
            if str(f['version']) != VERSION or f['support'].shape != (counts[-1], 5, DEPTH, 320):
                raise ValueError('Wrong order-calibrated state')
            params = dict(table=f['table'])
            for i, n in enumerate(counts):
                perm, cuts = f[f'orders_{n}'], f[f'boundary_{n}']
                if not np.array_equal(perm, arrangements(counts[:i+1])) or cuts.shape != (len(perm), i+1, 3, 11):
                    raise ValueError('Wrong virtual enrollment prefix')
                params[f'orders_{n}'], params[f'boundary_{n}'] = perm, cuts
            return cls(f['support'], counts, f['cuts'], f['audit'], params)


class Membership(BaseMembership):
    space, version, depth, arms, primary, backend = SPACE, VERSION, DEPTH, ARMS, PRIMARY, Order

    def identity_scores(self, h, arm):
        return h.reshape(2, -1)[int(ARMS.index(arm) >= 2)]
