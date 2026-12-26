"""Transfer a field's complex ridge coefficients across the same K enrollment packets."""
import numpy as np

from . import crossfield, window
from .crossfield import DEPTH, SPACE, extract


VERSION = 'osr-support-transfer-1'
ARMS = ('quartet', 'peak_event', 'combined', 'combined_event',
        'separate_fields', 'separate_event', 'shared_weights', 'shared_event')
PRIMARY = 'shared_event'


def unpack(f):
    a = f[..., :48].astype(float)+1j*f[..., 48:96].astype(float)
    return a[..., :20], a[..., 24:48]


def weights(probe, support):
    """Input (N,D), (C,K,D). The ridge tracks each dictionary's total energy."""
    gram = support.conj() @ support.swapaxes(1, 2)
    energy = np.trace(gram, axis1=1, axis2=2).real
    if np.any(energy < 1e-12) or not np.isfinite(energy).all():
        raise ValueError('Missing enrollment field')
    penalty = energy[:, None, None]*np.eye(support.shape[1])/support.shape[-1]
    coeff = np.linalg.solve(gram+penalty, support.conj() @ probe.T)
    return coeff.transpose(2, 0, 1)


def compare(probe, support, coeff):
    predicted = np.einsum('nck,ckd->ncd', coeff, support)
    actual = probe[:, None]
    norm = (abs(actual)**2).sum(2)
    size = (abs(predicted)**2).sum(2)
    error = (abs(predicted-actual)**2).sum(2)/np.maximum(norm+size, 1e-12)
    inner = abs((actual.conj()*predicted).sum(2))**2
    angular = np.maximum(1-inner/np.maximum(norm*size, 1e-12), 0.)
    gain = abs(np.log(norm+1e-12)-np.log(size+1e-12))
    return np.stack((np.log(error+1e-6), np.log(angular+1e-6), gain), axis=2)


def evidence(q, bank):
    # Width 12 per hypothesis: raw/restored x two predicted fields x three errors.
    own, transfer = [], []
    for p in (-2, -1):
        src = unpack(q[:, p])
        ref = unpack(bank[:, :, p])
        a = [weights(x, b) for x, b in zip(src, ref)]
        for j in (0, 1):
            own.append(compare(src[j], ref[j], a[j]))
            transfer.append(compare(src[j], ref[j], a[1-j]))
    return np.concatenate(own+transfer, axis=2), np.empty((len(q), 0))


def source_fit(x, rx, day, y, table):
    return crossfield.source_fit(x, rx, day, y, table, measure=evidence, arms=ARMS)


class SupportTransfer(window.Windows):
    depth, width, version = DEPTH, 139, VERSION

    @staticmethod
    def predict(q, bank, params):
        return crossfield.heads(q, bank, params, measure=evidence)


class Membership(crossfield.Membership):
    version, arms, primary, backend = VERSION, ARMS, PRIMARY, SupportTransfer

    def identity_scores(self, h, arm):
        return h.reshape(4, -1)[ARMS.index(arm)//2]
