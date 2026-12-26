"""Match the response pattern of an enrolled device, including its off-target scores."""
import numpy as np

from . import conditional
from .relative import SPACE, DEPTH, extract


VERSION = 'osr-response-signature-1'
ARMS = ('quartet', 'peak_event', 'combined', 'combined_event',
        'pattern', 'pattern_event', 'whitened', 'whitened_event')
PRIMARY = 'whitened_event'


def directions(template, precision):
    """Each filter has unit variance in its own background model."""
    raw = np.linalg.norm(template, axis=1)
    projected = template @ precision
    energy = np.sum(projected*template, axis=1)
    if np.any(energy <= 1e-12) or not np.isfinite(energy).all():
        raise ValueError('Undefined device signature')
    return template/raw[:, None], projected/np.sqrt(energy[:, None])


class Signature:
    blocks = 2

    @staticmethod
    def fit(held):
        model = conditional.null_model(held)
        mean = (held.mean(0)-model[0])/model[1]
        return np.vstack((model[:2], *directions(mean, model[2:])))

    @staticmethod
    def project(h, model):
        n = h.shape[1]
        z = (h-model[0])/model[1]
        return np.stack((z @ model[2:2+n].T, z @ model[2+n:].T))


def source_fit(x, rx, day, y, table):
    return conditional.source_fit(x, rx, day, y, table, geometry=Signature, arms=ARMS)


class Pattern(conditional.Conditional):
    version, geometry = VERSION, Signature


class Membership(conditional.Membership):
    version, arms, primary, backend = VERSION, ARMS, PRIMARY, Pattern

    def identity_scores(self, h, arm):
        return h.reshape(4, -1)[ARMS.index(arm)//2]
