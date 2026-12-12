"""Fold a calibrated mixture for read-only deployment, retaining no solver factors."""
from dataclasses import dataclass

import numpy as np

from .scalr_incremental import _views, _pair, _prior, _readonly


@dataclass(frozen=True)
class Readout:
    views: dict
    gate: object
    kernels: tuple
    intercept: np.ndarray
    prior_mass: float

    def score(self, features):
        x = _views(features, [spec for spec, _, _ in self.kernels])
        score = self.prior_mass * _prior(x[1.]['teacher_probs'], self.gate, len(self.intercept))
        score += self.intercept
        for spec, tau, alpha in self.kernels:
            score += _pair(x, self.views, spec, tau)[0] @ alpha
        return score


def fold(state):
    """Linearity permits summing endpoint and ridge coefficients per shared kernel."""
    pairs = state.weights.reshape(len(state.experts), 2)
    bias = np.zeros(state.count)
    merged = {}
    for expert, w in zip(state.experts, pairs):
        key = (expert.spec[:2], expert.tau)
        a = np.einsum('npc,p->nc', expert.alpha.reshape(len(state.y), 2, state.count), w)
        bias += w @ expert.intercept.reshape(2, state.count)
        if key in merged:
            merged[key] += a
        else:
            merged[key] = a
    kernels = tuple(((*key, None), tau, _readonly(a)) for (key, tau), a in merged.items())
    return Readout(state.views, state.gate, kernels, _readonly(bias), float(pairs[:, 1].sum()))
