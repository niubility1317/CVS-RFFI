"""WiSig standalone membership, contrasting real and complex periodic coherence."""
import numpy as np

from . import crossfield, relative, window
from .cycles import components
from .portable import Membership as BaseMembership


VERSION = 'osr-wisig-coherence-1'
SPACE = 'pamf-f0-2701-r69-wisig-coherence-v1'
ARMS = ('quartet', 'peak_event', 'combined', 'combined_event',
        'modulus', 'modulus_event', 'complex_lag', 'complex_event')
PRIMARY = 'complex_event'
DEPTH = 57


def block(iq, start):
    if iq.ndim != 3 or iq.shape[1:] != (2, 256):
        raise ValueError('Expected WiSig IQ pairs')
    z = iq[:, 0].astype(float)+1j*iq[:, 1]
    corr, mag, curve = components(z, start, 20, 7)
    packed = np.column_stack((corr, mag, curve.real, curve.imag))
    return np.pad(packed, ((0, 0), (0, 258)))


def extend(base, raw, restored):
    return np.concatenate((base, block(raw, 64)[:, None], block(restored, 40)[:, None]),
                          axis=1).astype('f')


def extract(raw, restored, encoder):
    return extend(relative.extract(raw, restored, encoder), raw, restored)


def cached_prefix(directory, role, ids):
    # Reuse only the fixed first 55 feature blocks. The mirror blocks are dropped.
    with np.load(directory/(role+'.npz'), allow_pickle=False) as data:
        if (str(data['space'])!='pamf-f0-2701-r69-stf-mirror-v1' or str(data['role'])!=role
                or not np.array_equal(data['ids'], ids)):
            raise ValueError('Incompatible frozen WiSig inputs')
        x = data['x']
    if x.shape!=(len(ids), 57, 320) or not np.isfinite(x[:, :55]).all():
        raise ValueError('Incomplete frozen frontend')
    return x[:, :55].copy()


def cached(directory, role, ids, raw, restored):
    return extend(cached_prefix(directory, role, ids), raw, restored)


def distances(a, b):
    """Squared differences in amplitude, phase curvature and two alternative lag features."""
    def sq(v):
        return np.sum(v*v, axis=-1)
    delta = a-b
    mag = sq(delta[..., 2:22])
    curve = sq(delta[..., 22:62])
    amplitude = (np.sqrt(sq(a[..., :2]))-np.sqrt(sq(b[..., :2])))**2
    return mag, curve, amplitude, sq(delta[..., :2])


def evidence(q, bank):
    a = q[:, None, None, -2:, :62].astype(float)
    b = bank[None, :, :, -2:, :62].astype(float)
    mag, curve, amplitude, phasor = distances(a, b)
    # Same class, same support pairs and same number of parameters on either side.
    out = []
    for lag in (amplitude, phasor):
        for value in (mag, curve, lag):
            out.extend((value.mean(2), np.median(value, axis=2)))
    return np.concatenate(out, axis=-1), np.empty((len(q), 0))


def source_fit(x, rx, day, y, table):
    return crossfield.source_fit(x, rx, day, y, table, measure=evidence, arms=ARMS)


class Coherence(window.Windows):
    depth, width, version = DEPTH, 139, VERSION

    @staticmethod
    def predict(q, bank, params):
        return crossfield.heads(q, bank, params, measure=evidence)


class Membership(BaseMembership):
    space, version, depth, arms, primary, backend = SPACE, VERSION, DEPTH, ARMS, PRIMARY, Coherence

    def identity_scores(self, h, arm):
        return h.reshape(4, -1)[ARMS.index(arm)//2]
