"""SCALR on the null space of both frozen source maps, with winner-utility calibration."""
from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_solve
from scipy.optimize import minimize
from scipy.special import expit

from . import scalr_incremental as base
from .scalr_constrained import adapt
from .orbit_cca import blocks

OLD = base.OLD
CHANNELS = (0, 5, 6, 7)  # identity and the three signature views
SIDE = ('native', 'linear_null', 'joint_null', 'mix_linear', 'mix_joint')
CAL = ('membership', 'utility', 'full')


def arms(k, n):
    names = ('reference',) + SIDE
    if k > 1:
        names += ('source_kernel', 'stack')
        if n:
            names += CAL
    return names


def _span(a):
    u, s, _ = np.linalg.svd(a, full_matrices=False)
    return base._readonly(u[:, s > s[0] * max(a.shape) * np.finfo(float).eps])


def bases(bridge):
    """Both maps act on the same normalized raw input, before their nonlinearities."""
    spaces = []
    for encoder in bridge.encoders:
        branch = []
        for j in CHANNELS:
            mu, _, projection, _ = encoder.parameters[j]
            first = encoder.neural[0][j][0].T.astype(np.float64)
            branch.append((mu, _span(projection), _span(np.column_stack((projection, first)))))
        spaces.append(branch)
    return spaces


def descriptors(parts, spaces):
    orbits = []
    for values, branch in zip(parts, spaces, strict=True):
        raw = blocks(values)
        paths = [[], [], []]
        for j, (mean, linear, both) in zip(CHANNELS, branch, strict=True):
            z = raw[j] - mean
            for path, span in zip(paths, (None, linear, both)):
                a = z if span is None else z - (z @ span) @ span.T
                norm = np.linalg.norm(a, axis=1, keepdims=True)
                if not np.isfinite(norm).all() or (norm <= 1e-12).any():
                    raise ValueError('Degenerate source-complement block')
                path.append(a / norm / np.sqrt(2 if j == 0 else 6))
        orbits.append(np.stack([np.column_stack(path) for path in paths], axis=1))
    return np.stack(orbits, axis=2)


def extract(reader, bridge, iq, columns, batch):
    from ..r42_suite_worker import orbit_features
    raw, _ = orbit_features(reader, iq, 'cuda:0', batch, True)
    mapped = bridge.transform(raw, restored=False, old_columns=columns)
    x = descriptors(bridge.split(raw), bases(bridge))
    return mapped, x, mapped['teacher_probs']


def _side_kernel(x, z, tau=None, labels=None):
    out, scales = [], []
    for i in range(3):
        sim = tuple(x[:, i, j] @ z[:, i, j].T for j in range(2))
        if tau is None:
            keep = labels < OLD
            pairs = keep[:, None] & keep[None, :] & (labels[:, None] != labels[None, :])
            band = tuple(float(np.median((2 - 2*a)[pairs])) for a in sim)
            if not all(t > 0 and np.isfinite(t) for t in band):
                raise ValueError('No B bandwidth')
        else:
            band = tau[i]
        scales.append(band)
        out.append(base.orbit.make_kernel(sim, band, .5, 'single'))
    return out, tuple(scales)


def _mixtures(kernels, source):
    return (*kernels, .5*(source + kernels[1]), .5*(source + kernels[2]))


def _kernel(ref, x, views, z, tau, y=None):
    products, tau = _side_kernel(x, z, tau, y)
    e = ref.experts[0]
    source = base._pair(views[0], views[1], e.spec, e.tau)[0]
    return _mixtures(products, source), tau


@dataclass(frozen=True)
class Heads:
    reference: base.State
    x: np.ndarray
    tau: tuple
    factors: tuple
    coefficients: tuple

    def evaluate(self, features, x):
        ref = self.reference
        views = base._views(features, [e.spec for e in ref.experts])
        outputs = base._outputs(views, ref.views, ref.experts, ref.gate, ref.count)[0]
        values = dict(reference=outputs @ ref.weights)
        if ref.k > 1:
            values['source_kernel'] = outputs[:, :, :2].mean(2)
        prior = .5 * base._prior(features['teacher_probs'], ref.gate, ref.count)
        kernels, _ = _kernel(ref, x, (views, ref.views), self.x, self.tau)
        for name, gram, (a, b) in zip(SIDE, kernels, self.coefficients, strict=True):
            values[name] = prior + gram @ a + b
        return values


def _heads(ref, x, previous=None):
    if len(x) != len(ref.y) or x.ndim != 4 or x.shape[1:3] != (3, 2):
        raise ValueError('Side channels are not aligned to physical rows')
    ridge = ref.experts[0].spec[2]
    cut = len(previous.x) if previous is not None else 0
    added = x[cut:]
    new_views = {s: {name: v[cut:] for name,v in d.items()} for s,d in ref.views.items()}
    diagonal, tau = _kernel(ref, added, (new_views, new_views), added,
                            previous.tau if cut else None, ref.y if not cut else None)
    if cut:
        cross, _ = _kernel(ref, previous.x, (previous.reference.views, new_views), added, tau)
    target = np.eye(ref.count)[ref.y] - .5*base._prior(ref.views[1.]['teacher_probs'], ref.gate, ref.count)
    factors, coefficients = [], []
    for j, gram in enumerate(diagonal):
        block = gram + ridge * np.eye(len(added))
        L = (base._extend(previous.factors[j], cross[j], block) if cut else np.linalg.cholesky(block))
        solved = cho_solve((L, True), np.column_stack((target, np.ones(len(target)))))
        intercept = solved[:, :-1].sum(0) / solved[:, -1].sum()
        alpha = solved[:, :-1] - solved[:, -1:] * intercept
        factors.append(base._readonly(L))
        coefficients.append((base._readonly(alpha), base._readonly(intercept)))
    return Heads(ref, base._readonly(x), tau, tuple(factors), tuple(coefficients))


def _crossfit(features, x, ref, fixed):
    """Including the inner selector: the outer held records have no fitted ancestors."""
    y, ids = ref.y, np.asarray(ref.ids)
    predictions = {name: np.empty((len(y), ref.count)) for name in ('reference',) + SIDE}
    def take(rows):
        return {key: value[rows] for key, value in features.items()}
    for train, held in base.folds(y, ref.ids):
        old, new = train[y[train] < OLD], train[y[train] >= OLD]
        b = base.fit_B(take(old), y[old], ids[old], fixed=fixed)
        current = adapt(b.append(take(new), y[new], ids[new]), b) if len(new) else b
        bank = _heads(current, x[np.r_[old,new]]).evaluate(take(held), x[held])
        for key in predictions:
            predictions[key][held] = bank[key]
    return predictions


def _mass(y):
    old = y < OLD
    if old.all():
        return np.full(len(y), 1./len(y))
    return np.where(old, .5/old.sum(), .5/(~old).sum())


def _stack(scores, y, k):
    ref = scores['reference']
    direction = np.stack([scores[key]-ref for key in SIDE], axis=-1)
    mass = np.sqrt(_mass(y))[:, None]
    X = (mass[:, :, None] * direction).reshape(-1, len(SIDE))
    residual = ((np.eye(ref.shape[1])[y]-ref)*mass).ravel()
    G = X.T @ X
    G += np.diag(np.diag(G)) / k
    b = X.T @ residual
    def loss(w):
        return .5*w @ G @ w - w @ b, G @ w - b
    opt = minimize(loss, np.zeros(len(SIDE)), jac=True, method='SLSQP', bounds=[(0.,1.)]*len(SIDE),
                   constraints={'type':'ineq', 'fun':lambda w: 1.-w.sum(), 'jac':lambda w:-np.ones_like(w)},
                   options={'ftol':1e-12, 'maxiter':200})
    if not opt.success or not np.isfinite(opt.x).all():
        raise FloatingPointError('Residual mixture: ' + opt.message)
    w = opt.x.clip(0.,1.)
    return base._readonly(w / max(1.,w.sum()))


def _evidence(scores):
    old, new = scores[:, :OLD], scores[:, OLD:]
    def top2(a):
        rank = np.partition(a, -2, axis=1)[:, -2:]
        return rank[:, 1], rank[:, 1]-rank[:, 0]
    o, om = top2(old)
    n, nm = top2(new)
    return np.column_stack((o-n, om-nm))


def _winner_mask(scores, y):
    own = np.where(y < OLD, scores[:, :OLD].argmax(1), OLD + scores[:, OLD:].argmax(1))
    return own == y


@dataclass(frozen=True)
class Risk:
    scale: float
    weight: np.ndarray
    informative: tuple

    def change(self, z):
        h = _evidence(z)
        return h @ self.weight[:2] + self.scale*self.weight[2] - h[:, 0]


def _risk(z, y, k, utility):
    # A wrong within-group winner cannot be fixed by changing only the group.
    mass = _mass(y)
    informative = _winner_mask(z, y) if utility else np.ones(len(y), bool)
    counts = tuple(int(np.sum(informative & region)) for region in (y < OLD, y >= OLD))
    features = _evidence(z)
    scale = max(float(np.sqrt(mass @ (features[:, 0]**2))), np.finfo(float).eps)
    X = np.column_stack((features/scale, np.ones(len(y))))
    sign = np.where(y < OLD, 1., -1.)
    prior = np.array([1.,0.,0.])
    def loss(w):
        error = -sign*(X @ w)
        diff = w-prior
        a = mass*informative
        return (a @ np.logaddexp(0.,error) + (diff @ diff)/(2*k),
                X.T @ (-a*sign*expit(error)) + diff/k)
    result = minimize(loss, prior, method='L-BFGS-B', jac=True,
                      bounds=[(0.,None),(0.,None),(None,None)])
    if not result.success or not np.isfinite(result.x).all():
        raise FloatingPointError('Registration risk: ' + result.message)
    return Risk(scale, base._readonly(result.x), counts)


def _correct(z, correction):
    result = z.copy()
    result[:, :OLD] += correction[:, None]
    return result


@dataclass(frozen=True)
class State:
    heads: Heads
    features: dict
    weights: object
    risks: tuple
    audit: dict

    def evaluate(self, features, x, p):
        values = self.heads.evaluate(features, x)
        ref = values['reference']
        if self.weights is not None:
            values['stack'] = ref + sum(w*(values[key]-ref) for key,w in zip(SIDE, self.weights))
        if self.risks:
            all_change, utility = [r.change(ref) for r in self.risks]
            values['membership'] = _correct(ref, all_change)
            values['utility'] = _correct(ref, utility)
            values['full'] = _correct(values['stack'], utility)
        return values


def fit(features, x, p, y, ids, fixed, previous=None, anchor=None):
    if len(x) != len(y) or not np.array_equal(features['teacher_probs'], p):
        raise ValueError('Unaligned physical support or old-head scores')
    if previous is None:
        ref = base.fit_B(features, y, ids, fixed=fixed)
    else:
        ref = previous.heads.reference.append(features, y, ids)
        if ref.k > 1:
            ref = adapt(ref, anchor.heads.reference)
        x = np.concatenate((previous.heads.x, x))
        features = {key: np.concatenate((previous.features[key], a)) for key,a in features.items()}
    heads = _heads(ref, x.copy(), previous.heads if previous else None)
    weights, risks = None, ()
    if ref.k > 1:
        held = _crossfit(features, x, ref, fixed)
        weights = _stack(held, ref.y, ref.k)
        if ref.count > OLD:
            risks = tuple(_risk(held['reference'], ref.y, ref.k, u) for u in (False,True))
    audit = dict(folds=0 if weights is None else 3, physical_K=ref.k, query_fit=False,
                 residual_weights=None if weights is None else dict(zip(SIDE, weights.tolist())),
                 risk=[dict(scale=r.scale, weight=r.weight.tolist(), informative=r.informative) for r in risks])
    return State(heads, features, weights, risks, audit)
