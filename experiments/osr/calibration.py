"""Stage-local likelihood calibration for two frozen independent matchers."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from .calendar import Extract, SPACE
from . import twins
from .portable import Membership as BaseMembership


VERSION = 'osr-enrollment-calibration-1'
ARMS = ('quartet', 'peak_event', 'cross_day', 'cross_event', 'scaled', 'scale_event',
        'fused', 'fused_event')
PRIMARY = 'fused_event'


def fit(h, start, joint):
    """Balanced same/different odds against new templates only, with an identity prior."""
    n = h.shape[-1]
    if h.shape != (4, 5*n, n) or not 0 <= start < n or not np.isfinite(h).all():
        raise ValueError('Expected complete held-support scores')
    pos = (np.arange(5*n)[:, None] % n == np.arange(start, n)).ravel()
    design = np.column_stack((h[0, :, start:].ravel(), h[3, :, start:].ravel(),
                              np.ones(len(pos))))
    # The five probes of a single registered identity share their template.
    weight = np.where(pos, .5/5, .5/(5*(n-1)))
    prior = np.array([1., 0., 0.])
    def loss(w):
        z = design @ w
        penalty = w - prior
        ll = np.logaddexp(0., np.where(pos, -z, z))
        g = design.T @ (weight * (expit(z) - pos)) + penalty
        return weight @ ll + .5 * (penalty @ penalty), g
    sol = minimize(loss, prior, method='L-BFGS-B', jac=True,
                   bounds=[(0., None), (0., None if joint else 0.), (None, None)])
    if not sol.success or not np.isfinite(sol.x).all():
        raise RuntimeError('Support calibration failed: ' + str(sol.message))
    return sol.x


def convert(h, coeff):
    first, second = h[0], h[3]
    if coeff.shape != (first.shape[1], 2, 3) or not np.isfinite(coeff).all():
        raise ValueError('Invalid device-specific score map')
    fused = first[:, :, None]*coeff[:, :, 0] + second[:, :, None]*coeff[:, :, 1] + coeff[:, :, 2]
    return np.stack((first, second, fused[:, :, 0], fused[:, :, 1]))


class Calibrated(twins.Twins):
    version = VERSION

    @classmethod
    def prepare(cls, held, params, counts):
        start = counts[-1] if counts else 0
        fitted = np.stack([fit(held, start, joint) for joint in (False, True)])
        added = np.repeat(fitted[None], held.shape[-1]-start, axis=0)
        coeff = np.concatenate((params['coeff'], added)) if start else added
        return convert(held, coeff), dict(table=params['table'], coeff=coeff)

    def margins(self, raw):
        return self.apply_scores(convert(raw, self.params['coeff']))

    def scores(self, q):
        return self.margins(twins.heads(q, self.x, self.params))

    @classmethod
    def load(cls, path):
        state = super().load(path)
        with np.load(path, allow_pickle=False) as f:
            state.params['coeff'] = f['coeff']
        return state


class Membership(BaseMembership):
    space, version, depth, arms, primary, backend = SPACE, VERSION, twins.DEPTH, ARMS, PRIMARY, Calibrated

    def identity_scores(self, h, arm):
        return h.reshape(4, -1)[ARMS.index(arm) // 2]
