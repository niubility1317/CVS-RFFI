"""Support-only SCALR candidate. B learns a convex readout, C appends kernel blocks.

The two columns of each mixing weight pair correspond to zero and unit
old-head priors. Both are solutions of the *same* regularized system.
"""
from dataclasses import dataclass
import numpy as np
from scipy.linalg import cho_solve, solve_triangular
from scipy.optimize import minimize

from . import adaptive_residual as r42, orbit_ensemble as orbit
from .nested_fisher import folds
from .support_ridge_prior import fit as fit_gate

OLD = 6
# Residual strength, geometry and ridge. All branches use an all-pairs
# inter-class bandwidth fitted on B, and a half-linear, half-local kernel.
EXPERTS = ((1., 'signature_identity'), (1., 'signature'),
           (1., 'signature_historical'), (0., 'signature_identity'))


def _readonly(x):
    x.setflags(write=False)
    return x


def _support(features, labels, ids, start, k):
    y = np.asarray(labels)
    ids = tuple(map(str, ids))
    if (y.ndim != 1 or y.dtype.kind not in 'iu' or not len(y) or
            len(ids) != len(y) or len(set(ids)) != len(ids)):
        raise ValueError('Invalid physical support identities or labels')
    if not np.array_equal(np.unique(y), np.arange(start, start + len(y) // k)) or len(y) % k:
        raise ValueError('Append contiguous new classes only, with the original K')
    if (np.unique(y, return_counts=True)[1] != k).any():
        raise ValueError('Unbalanced physical support')
    if any(len(a) != len(y) for a in features.values()) or features['teacher_probs'].shape != (len(y), OLD):
        raise ValueError('Mismatched physical rows or old-head columns')
    return _readonly(y.astype(np.int64)), ids


def _views(features, specs):
    return {s: orbit.normalize(r42.blend(features, s)) for s in sorted({s for s, _, _ in specs})}


def _pair(x, z, spec, tau=None, y=None):
    strength, geometry, _ = spec
    sim = orbit.similarities(x[strength], z[strength], geometry)
    distance = [np.maximum(2 - 2 * a, 0.) for a in sim]
    if tau is None:
        between = y[:, None] != y[None, :]
        tau = tuple(float(np.median(d[between])) for d in distance)
        if not all(np.isfinite(t) and t > 0 for t in tau):
            raise ValueError('Old support has no positive inter-class scale')
    return orbit.make_kernel(sim, tau, .5, 'single'), tau, (distance[0] + distance[1]) * .5


def _prior(p, gate, count):
    # Unit old-head contrast, not a pseudo-observation of a new class.
    bias = np.zeros((len(p), count))
    bias[:, :OLD] = gate.values(p)[:, None] * (p - 1 / OLD)
    return bias


def _extend(L, cross, block):
    """Cholesky factor of the enlarged system without refactoring its prefix."""
    v = solve_triangular(L, cross, lower=True)
    result = np.zeros((len(L) + len(block),) * 2)
    result[:len(L), :len(L)] = L
    result[len(L):, :len(L)] = v.T
    result[len(L):, len(L):] = np.linalg.cholesky(block - v.T @ v)
    return result


@dataclass(frozen=True)
class Expert:
    spec: tuple
    tau: tuple
    factor: np.ndarray
    alpha: np.ndarray
    intercept: np.ndarray


def _solve(spec, tau, factor, y, bias):
    # Shared Cholesky solves for labels, prior innovations and the free intercept.
    Y = np.eye(bias.shape[1])[y]
    targets = np.column_stack((Y, Y - bias))
    inv = cho_solve((factor, True), np.column_stack((targets, np.ones(len(y)))))
    b = inv[:, :-1].sum(0) / inv[:, -1].sum()
    a = inv[:, :-1] - inv[:, -1:] * b
    return Expert(spec, tau, _readonly(factor), _readonly(a), _readonly(b))


def _experts(views, y, specs, previous=None):
    p = views[1.]['teacher_probs']
    gate = fit_gate(p, y)
    bias = _prior(p, gate, int(y.max()) + 1)
    result = []
    if previous is not None:
        cut = len(previous.y)
        new = {s: {k: v[cut:] for k, v in x.items()} for s, x in views.items()}
    for i, spec in enumerate(specs):
        if previous is None:
            gram, tau, _ = _pair(views, views, spec, y=y)
            factor = np.linalg.cholesky(gram + spec[2] * np.eye(len(y)))
        else:
            parent = previous.experts[i]
            tau = parent.tau
            cross, _, _ = _pair(previous.views, new, spec, tau)
            gram, _, _ = _pair(new, new, spec, tau)
            factor = _extend(parent.factor, cross, gram + spec[2] * np.eye(len(gram)))
        # Gate and label width change in C. Recompute both right-hand sides,
        # including old rows, with the inherited factor. No stale B targets.
        result.append(_solve(spec, tau, factor, y, bias))
    return tuple(result), gate


def _outputs(x, views, experts, gate, count):
    bias = _prior(x[1.]['teacher_probs'], gate, count)
    scores, distances = [], []
    last_kernel = None
    for e in experts:
        # The two ridge penalties share the same query/support kernel.
        key = (e.spec[:2], e.tau)
        if key != last_kernel:
            cross, _, distance = _pair(x, views, e.spec, e.tau)
            nearest = distance.min(1)
            last_kernel = key
        pair = cross @ e.alpha + e.intercept
        pair[:, count:] += bias
        scores.extend(np.split(pair, 2, axis=1))
        distances.append(nearest)
    return np.stack(scores, axis=2), np.column_stack(distances)


def _calibrate(views, y, ids, specs):
    """Cross-fit all nuisance quantities, including both C4 and C8 bandwidths."""
    prior = np.full(2 * len(specs), 1 / (2 * len(specs)))
    if len(y) == OLD:
        return prior, dict(folds=0, rule='source_fixed')
    predictions = np.empty((len(y), OLD, len(prior)))
    split = folds(y, ids)
    for train, held in split:
        def subset(rows):
            return {s: {k: a[rows] for k, a in x.items()} for s, x in views.items()}
        tx = subset(train)
        experts, gate = _experts(tx, y[train], specs)
        predictions[held] = _outputs(subset(held), tx, experts, gate, OLD)[0]
    X = predictions.reshape(-1, len(prior))
    target = np.eye(OLD)[y].ravel()
    # A one-shot-equivalent penalty relative to the observed expert disagreement.
    centered = X - X.mean(1, keepdims=True)
    penalty = float(np.sum(centered ** 2) / len(prior) * OLD / len(y))
    def loss(w):
        error = X @ w - target
        delta = w - prior
        return (error @ error + penalty * (delta @ delta),
                2 * (X.T @ error + penalty * delta))
    solution = minimize(loss, prior, jac=True, method='SLSQP', bounds=[(0., 1.)] * len(prior),
                        constraints={'type': 'eq', 'fun': lambda w: w.sum() - 1.,
                                     'jac': lambda w: np.ones_like(w)},
                        options={'ftol': 1e-10, 'maxiter': 200})
    if not solution.success or not np.isfinite(solution.x).all():
        raise FloatingPointError('Support mixture solve failed: ' + solution.message)
    w = np.maximum(solution.x, 0.)
    w /= w.sum()
    return w, dict(folds=len(split), rule='physical_OOF_simplex', penalty=penalty,
                   objective_uniform=float(loss(prior)[0]), objective_fit=float(loss(w)[0]))


@dataclass(frozen=True)
class State:
    views: dict
    y: np.ndarray
    ids: tuple
    k: int
    experts: tuple
    gate: object
    weights: np.ndarray
    audit: dict

    @property
    def count(self):
        return len(self.y) // self.k

    def append(self, features, labels, ids):
        y, ids = _support(features, labels, ids, self.count, self.k)
        if set(self.ids).intersection(ids):
            raise ValueError('Repeated physical support across sessions')
        specs = [e.spec for e in self.experts]
        added = _views(features, specs)
        views = {s: {key: _readonly(np.concatenate((v, added[s][key])))
                     for key, v in x.items()} for s, x in self.views.items()}
        combined = _readonly(np.concatenate((self.y, y)))
        experts, gate = _experts(views, combined, specs, self)
        return State(views, combined, self.ids + ids, self.k, experts, gate, self.weights,
                     dict(self.audit, previous_rows=len(self.y), appended_rows=len(y),
                          gate=gate.audit(), factorization='block_cholesky'))

    def evaluate(self, features):
        """Return joint and source-geometry control scores, each with RF distances."""
        x = _views(features, [e.spec for e in self.experts])
        values, distance = _outputs(x, self.views, self.experts, self.gate, self.count)
        joint = values @ self.weights, distance @ self.weights.reshape(-1, 2).sum(1)
        control = values[:, :, :2].mean(2), distance[:, 0]
        return joint, control


def fit_B(features, labels, ids, *, fixed):
    # The all-pairs experts above are fixed for multi-shot registration. The
    # source K=1 bandwidth field is inactive there, including the K=4 inner fits.
    configs = {('signature_identity', 'all', .5, 'single')}
    if len(labels)>OLD:
        configs.add(('signature_identity', 'nearest', .5, 'single'))
    if (tuple(fixed['config']) not in configs
            or fixed['confidence_rule'] != orbit.RULE or fixed['K1_residual_strength'] != 1.
            or fixed['prior_weight'] != .5 or fixed['orbit_ensemble_weight'] != .5
            or fixed['ridge_reference_classes'] != OLD):
        raise ValueError('Expected frozen six-class R42 source rule')
    ridge = float(fixed['ridge'])
    if not np.isfinite(ridge) or ridge <= 0 or len(labels) < OLD or len(labels) % OLD:
        raise ValueError('Positive ridge and balanced B support required')
    k = len(labels) // OLD
    y, ids = _support(features, labels, ids, 0, k)
    specs = [(strength, geometry, lam) for strength, geometry in EXPERTS for lam in (ridge, .1)]
    if k == 1:
        specs = specs[:1]
    views = _views(features, specs)
    weights, audit = _calibrate(views, y, ids, specs)
    experts, gate = _experts(views, y, specs)
    return State(views, y, ids, k, experts, gate, _readonly(weights),
                 dict(audit, weights=weights.tolist(), specs=specs, physical_K=k,
                      query_fit=False, old_head_mass=float(weights[1::2].sum())))


def preserve_old(joint, old):
    """Replace only old-class contrasts, preserving the two competing maxima."""
    if joint.ndim != 2 or old.shape != (len(joint), OLD) or joint.shape[1] <= OLD:
        raise ValueError('Expected aligned B and all-class C scores')
    result = joint.copy()
    result[:, :OLD] = joint[:, :OLD].max(1, keepdims=True) + (old - old.max(1, keepdims=True))
    return result
