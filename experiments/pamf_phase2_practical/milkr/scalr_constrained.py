"""Class-incremental mixture update on physical support only."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
from scipy.optimize import minimize

from .scalr_incremental import OLD, _experts, _outputs, _readonly, _views, folds


def _conditional_oof(state):
    # Refit B bandwidths and the C prior strictly within each train partition.
    # Full-state weights are never used to produce held expert scores.
    y = state.y
    specs = [e.spec for e in state.experts]
    result = np.empty((len(y), state.count, len(state.weights)))
    for train, held in folds(y, state.ids):
        old = train[y[train] < OLD]
        def subset(rows):
            return {s: {k: v[rows] for k, v in x.items()} for s, x in state.views.items()}
        tx = subset(train)
        initial = subset(old)
        experts, _ = _experts(initial, y[old], specs)
        # This fold-local prefix is only used for its views, factors and length.
        prefix = SimpleNamespace(views=initial, experts=experts, y=y[old])
        updated, gate = _experts(tx, y[train], specs, prefix)
        result[held] = _outputs(subset(held), tx, updated, gate, state.count)[0]
    return result


def bounded_step(error, direction):
    """Maximum step in [0,1] with old mean loss increase <= one observation's share."""
    norm = float(np.sum(direction**2))
    if norm == 0:
        return 1.
    dot = float(np.sum(error * direction))
    budget = float(np.sum(error**2)) / len(error)
    if norm + 2 * dot <= budget:
        return 1.
    root = np.sqrt(dot**2 + norm * budget)
    return float(budget / (root + dot) if dot > 0 else (root - dot) / norm)


def adapt(state, anchor):
    if state.k < 2 or state.count <= OLD or anchor.count != OLD or anchor.k != state.k:
        raise ValueError('Balanced multi-shot C and matching B required')
    if state.ids[:len(anchor.ids)] != anchor.ids or state.experts[0].tau != anchor.experts[0].tau:
        raise ValueError('B anchor identity differs')
    scores = _conditional_oof(state)
    y = state.y
    old = y < OLD
    target = np.eye(state.count)[y]
    mass = np.where(old, .5 / old.sum(), .5 / (~old).sum())
    w0 = anchor.weights
    X = (scores * np.sqrt(mass[:, None, None])).reshape(-1, len(w0))
    Y = (target * np.sqrt(mass[:, None])).ravel()
    penalty = float(np.mean(np.sum((X - X.mean(1, keepdims=True))**2, axis=0))) / state.k
    def objective(w):
        e = X @ w - Y
        shift = w - w0
        return e @ e + penalty * (shift @ shift), 2 * (X.T @ e + penalty * shift)
    opt = minimize(objective, w0.copy(), jac=True, method='SLSQP', bounds=[(0., 1.)] * len(w0),
                   constraints={'type': 'eq', 'fun': lambda w: w.sum() - 1,
                                'jac': lambda w: np.ones_like(w)},
                   options={'ftol': 1e-10, 'maxiter': 200})
    if not opt.success or not np.isfinite(opt.x).all():
        raise FloatingPointError('C mixture solve failed: ' + opt.message)
    proposed = np.maximum(opt.x, 0.)
    proposed /= proposed.sum()
    before = scores[old] @ w0 - target[old]
    direction = scores[old] @ (proposed - w0)
    step = bounded_step(before, direction)
    final = w0 + step * (proposed - w0)
    def loss(t):
        return float(np.sum((before + t * direction)**2) / len(before))
    audit = dict(state.audit, rule='physical_OOF_group_balanced_C', step=step,
                 old_before=loss(0), old_proposed=loss(1), old_final=loss(step),
                 old_limit=loss(0) * (1 + 1 / len(before)), C_penalty=penalty,
                 B_weights=w0.tolist(), proposed=proposed.tolist(), weights=final.tolist(),
                 old_head_mass=float(final[1::2].sum()))
    return replace(state, weights=_readonly(final), audit=audit)


def evaluate(state, features):
    """One kernel evaluation for both the proposal and the constrained scores."""
    x = _views(features, [e.spec for e in state.experts])
    values, _ = _outputs(x, state.views, state.experts, state.gate, state.count)
    return values @ state.weights, values @ np.asarray(state.audit['proposed'])
