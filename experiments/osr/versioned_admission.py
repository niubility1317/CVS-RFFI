"""Sequential admission under changing feature coordinates, with no query memory."""
from functools import cached_property

import numpy as np

from . import admission, registration_wccn as w
from .spectral import SPACE, DEPTH, extract
from .portable import Membership as BaseMembership

VERSION = 'osr-wisig-versioned-admission-1'
ARMS = ('quartet', 'peak_event', 'center', 'center_event',
        'rolling_wccn', 'rolling_event', 'witness_event', 'dual_event')
PRIMARY = 'witness_event'


def advance(previous, current, h, anchor, split, cut):
    """A prior rejection can open only on a separately qualifying new device."""
    tests, win, _ = admission.values(h, h, split)
    eligible = win if cut[5] else np.minimum(win, tests[:, 1] - cut[1])
    confirm = anchor[:, split:].max(1) - anchor[:, :split].max(1)
    support = np.column_stack((eligible, np.minimum(eligible, confirm)))
    return np.minimum(current[:, None], np.maximum(previous, support))


class Versioned(w.Registration):
    version = VERSION

    @classmethod
    def register(cls, batch, previous=None, params=None):
        state = super().register(batch, previous, params)
        # Drop the fixed-geometry ablation. Preserve the rolling prefix as originally built.
        state.cuts = state.cuts[:, [0, 1, 3, 3]].copy()
        state.audit = state.audit[:, [0, 1, 3, 3]].copy()
        state.params = dict(state.params)
        if previous is not None:
            state.params[f'prior_{len(previous.x)}'] = previous.cuts.copy()
        return state

    @classmethod
    def load(cls, path):
        state = super().load(path)
        with np.load(path, allow_pickle=False) as f:
            for i, n in enumerate(state.counts[:-1]):
                prior = f[f'prior_{n}']
                if prior.shape != (i+1, 4, 3, 11):
                    raise ValueError('Mismatched historical boundary')
                state.params[f'prior_{n}'] = prior
        return state

    @cached_property
    def prepared(self):
        table = self.params['table']
        full = w.Comparison(self.x, table)
        transforms = [w.Comparison(self.x[:n], table, w.fit(self.x[:n])) for n in self.counts]
        return full, transforms

    def replay(self, quartet, center, rolling):
        if len(rolling) != len(self.counts):
            raise ValueError('Every registration prefix is required')
        for i, (n, h) in enumerate(zip(self.counts, rolling)):
            if h.shape != (len(center), n):
                raise ValueError('Incompatible per-device evidence')
            cuts = self.cuts if n == len(self.x) else self.params[f'prior_{n}']
            current = admission.history(h, h, self.counts[:i+1], cuts[:, 2])[:, 1]
            if i == 0:
                value = np.repeat(current[:, None], 2, axis=1)
            else:
                value = advance(value, current, h, center[:, :n], self.counts[i-1], cuts[-1,2,2])
        final = rolling[-1]
        scores, evidence = self.apply_scores(np.stack((quartet, center, final, final)))
        scores[:, 6:] = value
        return scores, evidence

    def scores(self, q):
        base, transforms = self.prepared
        quartet, center = base(q)
        return self.replay(quartet, center, [op(q)[1] for op in transforms])


class Membership(BaseMembership):
    space, version, depth, arms, primary, backend = SPACE, VERSION, DEPTH, ARMS, PRIMARY, Versioned

    def identity_scores(self, h, arm):
        return h.reshape(4, -1)[ARMS.index(arm)//2]


def cached_evidence(root, cfg, model, ids):
    """Read only blind per-template scores of the same frozen input and registration prefixes."""
    parent = root.parent / cfg['wccn_ref'] / 'osr'
    rolling = []
    for n, sid in zip(model.gate.counts, cfg['splits']):
        with np.load(parent/f'pred-{n}.npz', allow_pickle=False) as ref:
            if (str(ref['space'])!=SPACE or str(ref['split'])!=sid or not np.array_equal(ref['ids'],ids)
                    or ref['names'].tolist()!=list(model.names[:n]) or tuple(ref['arms'])!=w.ARMS):
                raise ValueError('Mismatched blind registration evidence')
            views = ref['evidence'].reshape(len(ids),4,n)
            if rolling and not np.allclose(center, views[:,1,:len(center[0])], atol=1e-8, rtol=1e-8):
                raise ValueError('The reference metric changed on previous devices')
            quartet, center = views[:,0], views[:,1]
            rolling.append(views[:,3])
    return model.gate.replay(quartet, center, rolling)
