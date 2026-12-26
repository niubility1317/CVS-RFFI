"""Rescue a new winner only when its early placement changes membership evidence."""
import numpy as np

from . import admission, order, spectral, transition
from .portable import Membership as BaseMembership
from .spectral import SPACE, DEPTH, extract


VERSION = 'osr-winner-removal-1'
ARMS = ('joint', 'event_odds', 'quartet', 'peak_event', 'early_free',
        'peak_budget', 'early_budget', 'effect_budget')
PRIMARY = 'effect_budget'


def trial(h, counts, params):
    """Pair exactly the same virtual orders with and without the new winner."""
    n, start, first = counts[-1], counts[-2], counts[0]
    who = start + h[:, start:].argmax(1)
    row = np.arange(len(h))
    win = h[row, who] - h[:, :start].max(1)
    values = np.empty((len(h), first, 2))
    cuts = params[f'virtual_{n}']
    for i, boundary in enumerate(cuts):
        perm = np.roll(np.arange(n), i)
        slot = (who+i) % n
        ix = np.flatnonzero(slot < first)
        if not len(ix):
            continue
        z = h[ix][:, perm]
        absent = z.copy()
        absent[np.arange(len(z)), slot[ix]] = -np.inf
        both = np.concatenate((z, absent))
        score = admission.history(both, both, counts, boundary)[:, 1]
        values[ix, slot[ix]] = np.stack(np.split(score, 2), axis=1)
    early = np.median(values[:, :, 0], axis=1)
    effect = np.median(values[:, :, 0] - values[:, :, 1], axis=1)
    evidence = np.column_stack((h[row, who], early, effect))
    if not np.isfinite(evidence).all():
        raise ValueError('Incomplete early-placement evidence')
    return np.minimum(early, win), evidence


def step(h, counts, cuts, params, previous, fit=False):
    control = admission.history(h, h, counts, cuts)[:, 1]
    if len(counts) == 1:
        return np.repeat(control[:, None], 4, axis=1)
    n = counts[-1]
    glob = transition.pool(h) - cuts[-1, 1, 0]
    rescue, evidence = trial(h, counts, params)
    if fit:
        budget = len(h)//50
        eligible = (glob >= 0) & (rescue >= 0) & (control < 0)
        rule = []
        for j, z in enumerate(evidence.T):
            fresh = eligible & (previous[:, j+1] < 0)
            threshold, free = transition.event_cut(z, fresh, budget)
            allowed = int((fresh & (free | (z >= threshold))).sum())
            if allowed > budget:
                raise RuntimeError('Extra admission budget exceeded')
            rule.append([threshold, int(free), len(h), int(fresh.sum()), budget, allowed])
        params[f'rule_{n}'] = np.asarray(rule)
    thresholds = params[f'rule_{n}']
    gains = evidence - thresholds[:, 0]
    gains[:, thresholds[:, 1].astype(bool)] = np.inf
    grant = np.column_stack((rescue, np.minimum(rescue[:, None], gains)))
    return np.minimum(glob[:, None], np.maximum(control[:, None], np.maximum(previous, grant)))


def replay(h, counts, cuts, params, fit_last=False):
    before = None
    for j, n in enumerate(counts):
        before = step(h[:, :n], counts[:j+1], cuts[:j+1], params, before,
                      fit=fit_last and j == len(counts)-1)
    return before


class Removal(admission.Admission):
    version = VERSION

    @classmethod
    def register(cls, batch, previous=None, params=None):
        state = super().register(batch, previous, params)
        x, counts = state.x, state.counts
        if len(counts) == 1:
            return state
        if min(np.diff([0, *counts])) < 3:
            raise ValueError('Need a nonempty cohort after two deletions')
        n = len(x)
        state.params = dict(state.params)
        held = np.concatenate([spectral.heads(x[:, i], np.delete(x, i, axis=1),
                                              state.params)[3] for i in range(5)])
        rotations = np.stack([np.roll(np.arange(n), i) for i in range(n)])
        state.params[f'virtual_{n}'] = order.fit_orders(held, counts, rotations)
        held[np.arange(len(held)), np.arange(len(held)) % n] = -np.inf
        replay(held, counts, state.cuts, state.params, fit_last=True)
        return state

    def margins(self, a, h):
        refs = super().margins(a, h)[:, [0, 1, 2, 5]]
        return np.column_stack((refs, replay(h, self.counts, self.cuts, self.params)))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as f:
            counts = f['counts'].tolist()
            if str(f['version']) != cls.version or f['support'].shape != (counts[-1], 5, DEPTH, 320):
                raise ValueError('Incorrect winner-removal snapshot')
            params = dict(table=f['table'])
            for i, n in enumerate(counts[1:], 2):
                virtual, rule = f[f'virtual_{n}'], f[f'rule_{n}']
                if virtual.shape != (n, i, 3, 11) or rule.shape != (3, 6):
                    raise ValueError('Invalid calibration rows')
                params[f'virtual_{n}'], params[f'rule_{n}'] = virtual, rule
            return cls(f['support'], counts, f['cuts'], f['audit'], params)


class Membership(BaseMembership):
    space, version, depth, arms, primary, backend = SPACE, VERSION, DEPTH, ARMS, PRIMARY, Removal

    def identity_scores(self, h, arm):
        return h.reshape(2, -1)[int(ARMS.index(arm) >= 2)]
