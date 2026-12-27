"""Support-only within-device covariance in a frozen WiSig comparison space."""
from functools import cached_property

import numpy as np

from . import admission, axis_transfer, relative, transition, window
from .compact_bank import WIDTHS
from .spectral import DEPTH, SPACE, extract
from .portable import Membership as BaseMembership

VERSION = 'osr-wisig-registration-wccn-1'
ARMS = ('quartet', 'peak_event', 'center', 'center_event',
        'fixed_wccn', 'fixed_event', 'rolling_wccn', 'rolling_event')
PRIMARY = 'rolling_event'
VIEWS = tuple((offset+j, d) for offset in (0, 21)
              for j, d in enumerate((64,)*8 + WIDTHS))


def shrinkage(samples):
    """OAS in the true feature width, with K-1 within-device contrasts per device."""
    n, k, d = samples.shape
    dof = n*(k-1)
    residual = (samples - samples.mean(1, keepdims=True)).reshape(n*k, d)
    gram = residual @ residual.T / dof
    tr = np.trace(gram)
    sq = np.square(gram).sum()
    denom = (dof+1-2/d)*(sq-tr**2/d)
    rho = min(1., ((1-2/d)*sq + tr**2)/denom) if denom > 0 else 1.
    if rho >= 1. or tr <= 0:
        return np.empty((0, d)), np.empty(0), 1.
    # Preserve the orthogonal complement. A common scale cancels in unit().
    eig, u = np.linalg.eigh(gram)
    keep = eig > eig[-1]*np.finfo(float).eps*max(gram.shape)
    eig = eig[keep]
    v = (u[:, keep].T @ residual) / np.sqrt(eig[:, None]*dof)
    scale = (1 + (1-rho)*eig/(rho*tr/d))**(-.5)
    return v, scale-1, rho


def fit(bank):
    return tuple(shrinkage(bank[:, :, i, :d].astype(float)) for i, d in VIEWS)


def apply(x, mapping):
    out = x.astype(float, copy=True)
    for (i, d), (v, gain, _) in zip(VIEWS, mapping, strict=True):
        a = out[..., i, :d]
        if len(v):
            a += ((a @ v.T)*gain) @ v
        a /= np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-12)
    return out


class Comparison:
    """Estimate a metric once on enrollment only, including inside each held fold."""
    def __init__(self, bank, table, metric=None):
        self.table, self.metric = table, metric
        self.bank = bank if metric is None else apply(bank, metric)
        x = self.bank.reshape(-1, DEPTH, 320)
        _, ref = relative.responses(x, self.bank[:relative.PANEL], table[0])
        self.means = ref.reshape(*bank.shape[:2], relative.PANEL, -1).mean(1)

    def __call__(self, q):
        if self.metric is not None:
            q = apply(q, self.metric)
        h, p = relative.responses(q, self.bank, self.table[0])
        ref = relative.match_features(h, p, self.means)
        native = axis_transfer.features(q, self.bank)[:, :, :12]
        z = np.concatenate((ref, native), axis=-1)
        return h, z @ self.table[2, :z.shape[2]] + self.table[2, -1]


def prepare(bank, table):
    base = Comparison(bank, table)
    fixed = Comparison(bank, table, fit(bank[:6]))
    rolling = fixed if len(bank)==6 else Comparison(bank, table, fit(bank))
    return base, fixed, rolling


def evidence(q, prepared):
    base, fixed, rolling = prepared
    h, center = base(q)
    reference = fixed(q)[1]
    update = reference if fixed is rolling else rolling(q)[1]
    return np.stack((h, center, reference, update))


def refit(held, counts):
    """Rebuild each prefix in today's metric. No historical cut in obsolete coordinates."""
    cuts = np.zeros((len(counts), 4, 3, 11))
    audit = np.zeros((len(counts), 4, 8), dtype=int)
    for i, n in enumerate(counts):
        for j in range(4):
            # Each validation record uses exactly four other observations per identity.
            h = held[j, :, :n, :n].reshape(-1, n)
            q05 = np.quantile(transition.pool(h), .05)
            entry, diag = admission.fit_entry(h, h, counts[:i], cuts[:i, j], q05)
            cuts[i, j, :2, 0] = q05
            cuts[i, j, 2] = entry
            audit[i, j] = diag[1]
    return cuts, audit


class Registration(window.Windows):
    depth, width, version = DEPTH, 139, VERSION

    @staticmethod
    def comparisons(bank, params):
        return prepare(bank, params['table'])

    @classmethod
    def register(cls, batch, previous=None, params=None):
        if batch.ndim != 4 or batch.shape[1:] != (5, DEPTH, 320) or not len(batch):
            raise ValueError('Need five dual-path features per registered device')
        if previous is None:
            if (len(batch) != 6 or params is None or params['table'].shape != (4, 139)
                    or not np.isfinite(params['table']).all()):
                raise ValueError('Need the initial six devices and frozen comparison table')
            bank, counts = batch.copy(), [6]
        else:
            if params is not None or not isinstance(previous, cls):
                raise ValueError('Incompatible deployment or replacement weights')
            params = previous.params
            bank = np.concatenate((previous.x, batch))
            counts = previous.counts + [len(bank)]
        held = np.stack([evidence(bank[:, i], cls.comparisons(np.delete(bank, i, axis=1), params))
                         for i in range(5)], axis=1)
        if not np.isfinite(held).all():
            raise ValueError('Invalid support comparison')
        cuts, audit = refit(held, counts)
        return cls(bank, counts, cuts, audit, params)

    @cached_property
    def prepared(self):
        return self.comparisons(self.x, self.params)

    def scores(self, q):
        return self.apply_scores(evidence(q, self.prepared))


class Membership(BaseMembership):
    space, version, depth, arms, primary, backend = SPACE, VERSION, DEPTH, ARMS, PRIMARY, Registration

    def identity_scores(self, h, arm):
        return h.reshape(4, -1)[ARMS.index(arm)//2]
