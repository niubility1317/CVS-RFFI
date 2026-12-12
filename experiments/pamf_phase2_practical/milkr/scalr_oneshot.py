"""K=1: condition each query/support pair on the remaining registered observations."""
from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_solve

from . import scalr_incremental as base


def arms(k, n):
    if k != 1:
        raise ValueError('One-shot support required')
    return ('no_prior', 'energy', 'conditional', 'trust', 'full')


def extract(reader, bridge, iq, columns, batch):
    from ..scalr_pilot import _map
    f = _map(reader, bridge, iq, columns, batch)
    return f, f['z_id'], f['teacher_probs']


def dual(L):
    A = cho_solve((L, True), np.eye(len(L)))
    v = A.sum(1)
    d = float(v.sum())
    if d <= 0:
        raise FloatingPointError('Degenerate intercept')
    return A-np.outer(v, v)/d, v/d, 1/d


def influences(cross, ridge, Q, r, offset):
    membership = cross @ Q + r
    variance = 1 + ridge - np.sum(cross * membership, axis=1) - cross @ r + offset
    if np.any(variance <= 0) or np.any(np.diag(Q) <= 0):
        raise FloatingPointError('Invalid predictive or deletion variance')
    diag = np.diag(Q)
    med = np.median(diag)
    energy = membership * np.sqrt(med / diag)
    # In K=1, leaving out identity i removes precisely one row. The conditional
    # variance given the other identities is v + membership_i**2 / Q_ii.
    conditional = energy / np.sqrt(1 + membership**2 / (variance[:, None] * diag))
    return membership, energy, conditional


@dataclass(frozen=True)
class State:
    source: base.State
    Q: np.ndarray
    r: np.ndarray
    offset: float
    prior: np.ndarray
    beta: float
    audit: dict

    def evaluate(self, features, x, p):
        src = self.source
        expert = src.experts[0]
        views = base._views(features, [expert.spec])
        cross = base._pair(views, src.views, expert.spec, expert.tau)[0]
        h, e, c = influences(cross, expert.spec[2], self.Q, self.r, self.offset)
        # Column order follows registered classes even when support is shuffled.
        order = np.argsort(src.y)
        innovation = base._prior(p, src.gate, src.count) - h @ self.prior
        return dict(no_prior=h[:, order], energy=e[:, order]+.5*innovation,
                    conditional=c[:, order]+.5*innovation, trust=h[:, order]+self.beta*innovation,
                    full=c[:, order]+self.beta*innovation)


def fit(features, x, p, y, ids, fixed, previous=None, anchor=None):
    if len(np.unique(y)) != len(y) or not np.array_equal(features['teacher_probs'], p):
        raise ValueError('Require aligned one-shot rows and head scores')
    source = (base.fit_B(features, y, ids, fixed=fixed) if previous is None else
              previous.source.append(features, y, ids))
    if source.k != 1:
        raise ValueError('K=1 only')
    Q, r, offset = dual(source.experts[0].factor)
    prior = base._prior(source.views[1.]['teacher_probs'], source.gate, source.count)
    target = np.eye(source.count)[source.y]
    energy = float(np.sum(prior * (Q @ prior)))
    alignment = float(np.sum(target * (Q @ prior)))
    # Shrink toward the original half prior with one mean identity energy.
    weight = float(np.trace(Q) / source.count)
    beta = float(np.clip((alignment + .5*weight)/(energy + weight), 0, 1))
    audit = dict(beta=beta, prior_energy=energy, alignment=alignment, shrinkage=weight,
                 physical_rows=len(source.y), query_fit=False, identity_deletion=True)
    return State(source, base._readonly(Q), base._readonly(r), offset, base._readonly(prior), beta, audit)
