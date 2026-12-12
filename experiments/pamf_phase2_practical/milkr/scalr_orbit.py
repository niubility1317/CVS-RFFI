"""Phase contrasts as zero-target observations; independent calibration of two kinds of competition."""
from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_solve
from scipy.optimize import minimize

from . import scalr_incremental as base
from .scalr_constrained import _conditional_oof, adapt

OLD = base.OLD


def arms(k, n):
    basic = ('reference', 'mean', 'contrast')
    if k == 1:
        return basic
    return basic + ('calibration_only', 'full_mean', 'full') + (('within', 'boundary') if n else ())


def _tau(x, y):
    # Scale estimated once per train fold. Swapping the two C4 cosets leaves
    # the multiset of inter-class distances unchanged, even per observation.
    old = y < OLD
    out = []
    for values in (x[old, :2], x[old, 2:]):
        a = values.reshape(-1, values.shape[2])
        labels = np.repeat(y[old], values.shape[1])
        d = (2 - 2 * (a @ a.T))[labels[:, None] != labels[None, :]]
        out.append(float(np.median(d)))
    if not all(np.isfinite(v) and v > 0 for v in out):
        raise ValueError('No positive B inter-class scale')
    return tuple(out)


def _kernel(a, b, tau):
    sim = a @ b.T
    return .5 * (sim + np.exp(-np.maximum(2 - 2 * sim, 0.) / tau))


def _block(a, b, tau, *, query=False):
    # A record consists of the shared C8 descriptor and either C4 coset.
    # Apply [[1,1],[1,-1]]/2 to both sides of the C4 Gram matrix.
    n, m = len(a), len(b)
    x = a[:, :2].reshape(2*n, -1)
    z = b[:, :2].reshape(2*m, -1)
    kernel = _kernel(x, z, tau[0]).reshape(n, 2, m, 2)
    even, odd = kernel[:, 0], kernel[:, 1]
    mean = (even + odd) * .5
    first = np.empty((n, m, 2))
    first[:, :, 0] = .25 * (mean[:, :, 0] + mean[:, :, 1]) + .5 * _kernel(a[:, 2], b[:, 2], tau[1])
    first[:, :, 1] = .25 * (mean[:, :, 0] - mean[:, :, 1])
    if query:
        return first.reshape(n, 2*m)
    delta = (even - odd) * .5
    result = np.empty((n, 2, m, 2))
    result[:, 0] = first
    result[:, 1, :, 0] = .25 * (delta[:, :, 0] + delta[:, :, 1])
    result[:, 1, :, 1] = .25 * (delta[:, :, 0] - delta[:, :, 1])
    return result.reshape(2*n, 2*m)


def _solve(L, target, stride):
    # Only identity rows have an intercept. Contrast rows must predict zero.
    offset = np.zeros(len(L))
    offset[::stride] = 1
    rhs = np.zeros((len(L), target.shape[1] + 1))
    rhs[::stride, :-1] = target
    rhs[:, -1] = offset
    solved = cho_solve((L, True), rhs)
    b = (offset @ solved[:, :-1]) / (offset @ solved[:, -1])
    alpha = solved[:, :-1] - solved[:, -1:] * b
    return base._readonly(alpha), base._readonly(b)


@dataclass(frozen=True)
class Phase:
    x: np.ndarray
    tau: tuple
    gate: object
    factors: tuple
    solutions: tuple

    def outputs(self, x, prob):
        cross = _block(x, self.x, self.tau, query=True)
        scores = []
        for stride, (alpha, intercept) in enumerate(self.solutions, 1):
            pair = (cross[:, ::2] if stride == 1 else cross) @ alpha + intercept
            count = pair.shape[1] // 2
            pair[:, count:] += base._prior(prob, self.gate, count)
            scores.append(np.stack(np.split(pair, 2, axis=1), axis=2))
        return scores


def phase_fit(x, prob, y, ridge, previous=None):
    if x.ndim != 3 or x.shape[:2] != (len(y), 3) or not np.isfinite(x).all():
        raise ValueError('Expected two C4 cosets and one C8 vector per support')
    if not np.allclose(np.linalg.norm(x, axis=2), 1, atol=1e-6):
        raise ValueError('Phase kernel requires unit descriptors')
    tau = previous.tau if previous is not None else _tau(x, y)
    cut = len(previous.x) if previous is not None else 0
    if cut and not np.array_equal(previous.x, x[:cut]):
        raise ValueError('Old phase support differs')
    added = x[cut:]
    gram = _block(added, added, tau)
    cross = _block(x[:cut], added, tau) if cut else None
    # Noise variance for a contrast includes its own energy. A vanishing
    # difference is never divided by a small phase norm.
    diagonal = np.full(len(gram), ridge)
    diagonal[1::2] += np.maximum(np.diag(gram)[1::2], 0.)
    gram += np.diag(diagonal)
    gate = base.fit_gate(prob, y)
    Y = np.eye(int(y.max()) + 1)[y]
    targets = np.column_stack((Y, Y - base._prior(prob, gate, Y.shape[1])))
    factors, solutions = [], []
    for index, step in enumerate((2, 1)):
        block = gram[::step, ::step]
        L = (base._extend(previous.factors[index], cross[::step, ::step], block)
             if cut else np.linalg.cholesky(block))
        factors.append(base._readonly(L))
        solutions.append(_solve(L, targets, index + 1))
    return Phase(base._readonly(x.copy()), tau, gate, tuple(factors), tuple(solutions))


def _conditional_weights(scores, y, k):
    # Center within each competing group. Common offsets do not affect identity.
    count, size = scores.shape[1:]
    target = (np.eye(count)[y] - 1/count).ravel()
    X = (scores - scores.mean(1, keepdims=True)).reshape(-1, size)
    uniform = np.full(size, 1 / size)
    penalty = float(np.sum((X - X.mean(1, keepdims=True))**2) / (size * k))
    def loss(w):
        e, delta = X @ w - target, w - uniform
        return e @ e + penalty * (delta @ delta), 2 * (X.T @ e + penalty * delta)
    result = minimize(loss, uniform, method='SLSQP', jac=True, bounds=[(0, 1)]*size,
                      constraints={'type': 'eq', 'fun': lambda w: w.sum()-1, 'jac': lambda w: np.ones_like(w)},
                      options={'ftol': 1e-10, 'maxiter': 200})
    if not result.success or not np.isfinite(result.x).all():
        raise FloatingPointError('Within-group fit failed: ' + result.message)
    w = np.maximum(result.x, 0)
    return base._readonly(w / w.sum())


def _gaps(scores):
    return scores[:, :OLD].max(1) - scores[:, OLD:].max(1)


@dataclass(frozen=True)
class Competition:
    old: np.ndarray
    new: object
    boundary: object
    scale: float

    def evaluate(self, scores, reference=None):
        left = scores[:, :OLD] @ self.old
        if self.new is None:
            return left
        right = scores[:, OLD:] @ self.new
        gap = _gaps(scores) @ self.boundary[:-1] / self.scale + self.boundary[-1]
        def combine(a, b, d):
            return np.column_stack((a - a.max(1, keepdims=True) + d[:, None],
                                    b - b.max(1, keepdims=True)))
        full = combine(left, right, gap)
        if reference is None:
            return full
        return (full, combine(left, right, _gaps(reference)),
                combine(reference[:, :OLD], reference[:, OLD:], gap))


def calibrate(scores, y, k):
    from scipy.special import expit
    old = y < OLD
    left = _conditional_weights(scores[old, :OLD], y[old], k)
    if old.all():
        return Competition(left, None, None, 1.)
    right = _conditional_weights(scores[~old, OLD:], y[~old] - OLD, k)
    gap = _gaps(scores)
    mass = np.where(old, .5 / old.sum(), .5 / (~old).sum())
    scale = max(float(np.sqrt(mass @ (gap**2).mean(1))), np.finfo(float).eps)
    X = np.column_stack((gap / scale, np.ones(len(y))))
    sign = 2. * old - 1.
    anchor = np.r_[np.full(gap.shape[1], 1 / gap.shape[1]), 0.]
    def loss(w):
        error = -sign * (X @ w)
        shift = w - anchor
        return (mass @ np.logaddexp(0., error) + shift @ shift / (2*k),
                X.T @ (-mass * sign * expit(error)) + shift / k)
    res = minimize(loss, anchor, jac=True, method='L-BFGS-B',
                   bounds=[(0., None)] * gap.shape[1] + [(None, None)])
    if not res.success or not np.isfinite(res.x).all():
        raise FloatingPointError('Group margin fit failed: ' + res.message)
    return Competition(left, right, base._readonly(res.x), scale)


def _calibrators(ref, x, p, ridge):
    y, k = ref.y, ref.k
    specs = [e.spec for e in ref.experts]
    # Old-only folds are also valid in _conditional_oof: use the B solver
    # directly, since there is no block to append in that case.
    c = ref.count
    ordinary = _conditional_oof(ref) if c > OLD else np.empty((len(y), c, 2*len(specs)))
    paired = [np.empty((len(y), c, 2)) for _ in range(2)]
    for train, held in base.folds(y, ref.ids):
        if c == OLD:
            def take(rows):
                return {s: {key: v[rows] for key, v in d.items()} for s, d in ref.views.items()}
            tv = take(train)
            experts, gate = base._experts(tv, y[train], specs)
            ordinary[held] = base._outputs(take(held), tv, experts, gate, c)[0]
        fitted = phase_fit(x[train], p[train], y[train], ridge)
        for bank, result in zip(paired, fitted.outputs(x[held], p[held])):
            bank[held] = result
    return (calibrate(ordinary, y, k),
            *(calibrate(np.concatenate((ordinary, a), axis=2), y, k) for a in paired))


@dataclass(frozen=True)
class State:
    reference: base.State
    phase: Phase
    probabilities: np.ndarray
    calibrators: tuple

    def evaluate(self, features, x, p):
        ref = self.reference
        views = base._views(features, [e.spec for e in ref.experts])
        outputs = base._outputs(views, ref.views, ref.experts, ref.gate, ref.count)[0]
        mean, contrast = self.phase.outputs(x, p)
        z = dict(reference=outputs @ ref.weights, mean=mean.mean(2), contrast=contrast.mean(2))
        if self.calibrators:
            only, averaged, combined = self.calibrators
            z['calibration_only'] = only.evaluate(outputs)
            z['full_mean'] = averaged.evaluate(np.concatenate((outputs, mean), axis=2))
            final = combined.evaluate(np.concatenate((outputs, contrast), axis=2), z['reference'])
            if ref.count == OLD:
                z['full'] = final
            else:
                z['full'], z['within'], z['boundary'] = final
        return z


def fit(features, x, p, y, ids, fixed, previous=None, anchor=None):
    if len(x) != len(y) or p.shape != (len(y), OLD):
        raise ValueError('Phase rows or old-head columns differ')
    if previous is None:
        ref = base.fit_B(features, y, ids, fixed=fixed)
    else:
        ref = previous.reference.append(features, y, ids)
        if ref.k > 1:
            ref = adapt(ref, anchor.reference)
        x = np.concatenate((previous.phase.x, x))
        p = np.concatenate((previous.probabilities, p))
    ridge = float(fixed['ridge'])
    phase = phase_fit(x, p, ref.y, ridge, previous.phase if previous else None)
    mix = _calibrators(ref, x, p, ridge) if ref.k > 1 else ()
    return State(ref, phase, base._readonly(p.copy()), mix)
