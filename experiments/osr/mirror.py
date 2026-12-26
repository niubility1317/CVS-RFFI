"""Short-training comb response after cancelling log-quadratic channel terms."""
import numpy as np

from . import crossfield, relative, window
from .portable import Membership as BaseMembership

VERSION = 'osr-stf-mirror-1'
SPACE = 'pamf-f0-2701-r69-stf-mirror-v1'
ARMS = ('quartet', 'peak_event', 'combined', 'combined_event',
        'antisymmetric', 'antisymmetric_event', 'symmetric', 'symmetric_event')
PRIMARY = 'symmetric_event'
DEPTH = 57
# IEEE 802.11-2007, (17-6), in order of increasing |k| on each side.
BINS = np.array([[1, 2, 3, 4, 5, 6], [-1, -2, -3, -4, -5, -6]])
SIGN = np.array([[-1, -1, 1, 1, 1, 1], [1, -1, -1, 1, -1, 1]])


def project(z):
    """Homogeneous representation of three adjacent third differences per side."""
    scale = abs(z).max(axis=(1, 2), keepdims=True)
    if not np.isfinite(scale).all() or (scale < 1e-12).any():
        raise ValueError('Missing training tones')
    x = z / scale
    left = x[..., :3] * x[..., 2:5]**3
    right = x[..., 1:4]**3 * x[..., 3:6]
    # Put even k in numerator for all three windows.
    swap = np.array([True, False, True])
    p, q = np.where(swap, right, left), np.where(swap, left, right)
    ab = 2*p*q.conj()
    t, u = abs(p)**2, abs(q)**2
    norm = (t+u)[..., None]
    v = np.stack((t-u, ab.real, ab.imag), axis=-1)
    return np.divide(v, norm, out=np.zeros_like(v), where=norm > 0)


def features(iq, delay):
    if iq.ndim != 3 or iq.shape[1:] != (2, 256):
        raise ValueError('Expected complete received IQ')
    z = iq[:, 0].astype(float)+1j*iq[:, 1]
    part = z[:, 40+delay:180+delay].reshape(-1, 7, 20)
    step = np.angle((part[:, 1:]*part[:, :-1].conj()).sum((1, 2)))
    t = np.arange(7)
    aligned = part*np.exp(-1j*step[:, None, None]*t[None, :, None])
    delta = np.angle((aligned*aligned.mean(1, keepdims=True).conj()).sum(2))
    step += delta @ (t-3)/28.
    time = t[:, None]+np.arange(20)/20.
    mean = (part*np.exp(-1j*step[:, None, None]*time)).mean(1)
    tones = np.fft.fft(mean, axis=1)[:, BINS]*SIGN
    side = project(tones)
    return np.pad(side.reshape(len(z), 18), ((0, 0), (0, 302)))


def extract(raw, restored, encoder):
    return np.concatenate((relative.extract(raw, restored, encoder),
                           features(raw, 24)[:, None], features(restored, 0)[:, None]),
                          axis=1).astype('f')


def save_frontend(root, role, x, ids):
    # Private to the run. The deployment state never contains held/query features.
    directory = root/('prediction-input' if role == 'query' else 'source-input')
    directory.mkdir(exist_ok=True)
    with (directory/(role+'.npz')).open('xb') as stream:
        np.savez(stream, space=SPACE, role=role, ids=ids, x=x)


def components(v):
    # [packet, raw/restore, positive/negative, starting tone, sphere coordinate]
    x = v[:, -2:, :18].reshape(len(v), 2, 2, 3, 3).astype(float)
    return .5*(x[:, :, 0]-x[:, :, 1]), .5*(x[:, :, 0]+x[:, :, 1])


def evidence(q, bank):
    c, k = bank.shape[:2]
    parts = []
    for a, b in zip(components(q), components(bank.reshape(c*k, DEPTH, 320))):
        dist = ((a[:, None]-b[None])**2).sum(-1).reshape(len(q), c, k, 6)
        parts.extend((dist.mean(2), np.median(dist, axis=2)))
    return np.concatenate(parts, axis=-1), np.empty((len(q), 0))


def source_fit(x, rx, day, y, table):
    return crossfield.source_fit(x, rx, day, y, table, measure=evidence, arms=ARMS)


class Mirror(window.Windows):
    depth, width, version = DEPTH, 139, VERSION

    @staticmethod
    def predict(q, bank, params):
        return crossfield.heads(q, bank, params, measure=evidence)


class Membership(BaseMembership):
    space, version, depth, arms, primary, backend = SPACE, VERSION, DEPTH, ARMS, PRIMARY, Mirror

    def identity_scores(self, h, arm):
        return h.reshape(4, -1)[ARMS.index(arm)//2]
