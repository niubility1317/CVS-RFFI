"""Support-trained softmax in a phase-conditioned RKHS with selective function retention."""
from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_solve, solve_triangular
from scipy.optimize import minimize
from scipy.special import logsumexp

from . import scalr_incremental as base
from .scalr_orbit import _block, phase_fit


def arms(k, n):
    return ('ce', 'retain_all', 'retain_relative') if n else ('ce',)


def _objective(w, design, offset, y, ridge, history, relative):
    W = w.reshape(design.shape[1], offset.shape[1])
    logits = design @ W + offset
    normalizer = logsumexp(logits, axis=1)
    loss = float((normalizer - logits[np.arange(len(y)), y]).mean() + ridge * .5 * (w @ w))
    grad = np.exp(logits - normalizer[:, None])
    grad[np.arange(len(y)), y] -= 1
    grad /= len(y)
    if history is not None:
        width = history.shape[1]
        delta = logits[:, :width] - history
        if relative:
            delta -= delta.mean(1, keepdims=True)
        loss += .5 * float(np.mean(delta**2))
        grad[:, :width] += delta / delta.size
    return loss, (design.T @ grad + ridge * W).ravel()


def _condition(phase, ridge):
    gram = _block(phase.x, phase.x, phase.tau)
    delta = gram[1::2, 1::2].copy()
    delta.flat[::len(delta)+1] += ridge + np.maximum(np.diag(delta), 0.)
    correction = cho_solve((np.linalg.cholesky(delta), True), gram[1::2, ::2])
    gram = gram[::2, ::2] - gram[::2, 1::2] @ correction
    L = np.linalg.cholesky(gram + ridge * np.eye(len(gram)))
    return correction, L, solve_triangular(L, gram.T, lower=True).T


def _offset(p, phase, count):
    # Half-strength source prior in log-odds units: contrast of a 95% old
    # identity against the uniformly distributed remaining five identities.
    return .5 * np.log(19 * (base.OLD - 1)) * base._prior(p, phase.gate, count)


@dataclass(frozen=True)
class State:
    phase: object
    p: np.ndarray
    ids: tuple
    y: np.ndarray
    k: int
    coefficients: dict
    audit: dict

    def evaluate(self, features, x, p):
        cross = _block(x, self.phase.x, self.phase.tau, query=True)
        prior = _offset(p, self.phase, len(self.y) // self.k)
        return {arm: cross @ alpha + prior for arm, alpha in self.coefficients.items()}


def fit(features, x, p, y, ids, fixed, previous=None, anchor=None):
    if previous is None:
        if len(y) < base.OLD or len(y) % base.OLD:
            raise ValueError('Balanced B support required')
        k, start = len(y) // base.OLD, 0
    else:
        k, start = previous.k, len(previous.y) // previous.k
    y, ids = base._support(features, y, ids, start, k)
    if x.shape[0] != len(y) or p.shape != (len(y), base.OLD):
        raise ValueError('Wrong phase sample count')
    if previous is not None:
        if set(previous.ids) & set(ids):
            raise ValueError('Repeated physical support across sessions')
        x, p = np.vstack((previous.phase.x, x)), np.vstack((previous.p, p))
        ids, y = previous.ids + ids, np.r_[previous.y, y]
    count = len(y) // k
    ridge = float(fixed['ridge'])
    if not np.isfinite(ridge) or ridge <= 0:
        raise ValueError('Positive frozen source ridge required')
    phase = phase_fit(x, p, y, ridge, previous.phase if previous else None)
    correction, L, design = _condition(phase, ridge)
    prior = _offset(p, phase, count)
    past = previous.evaluate(None, x, p) if previous else {}
    coefficients, audit = {}, {}
    for arm in arms(k, count - base.OLD):
        teacher = None if arm == 'ce' else past[arm if arm in past else 'ce']
        initial = np.zeros((len(y), count)).ravel()
        args = (design, prior, y, ridge, teacher, arm == 'retain_relative')
        result = minimize(_objective, initial, args=args, jac=True, method='L-BFGS-B',
                          options={'ftol': 1e-10, 'gtol': 1e-7, 'maxiter': 400})
        if not result.success or not np.isfinite(result.x).all():
            raise FloatingPointError('Margin training failed: ' + result.message)
        W = result.x.reshape(len(y), count)
        a = solve_triangular(L.T, W, lower=False)
        alpha = np.empty((2*len(y), count))
        alpha[::2], alpha[1::2] = a, -correction @ a
        coefficients[arm] = base._readonly(alpha)
        audit[arm] = dict(iterations=int(result.nit), objective_start=_objective(initial, *args)[0],
                          objective_final=float(result.fun), grad_inf=float(np.max(np.abs(result.jac))),
                          teacher_columns=0 if teacher is None else teacher.shape[1],
                          physical_rows=len(y), regularization=ridge, query_fit=False)
    return State(phase, base._readonly(p.copy()), ids, base._readonly(y), k, coefficients, audit)
