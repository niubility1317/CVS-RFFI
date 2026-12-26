"""Compare replica-mean distances with repeat-corrected spectral distances."""
import numpy as np

from . import crossfield, relative, spectral, window
from .portable import Membership as BaseMembership


VERSION = 'osr-stf-replicates-1'
SPACE = 'pamf-f0-2701-r69-stf-replicates-v1'
ARMS = ('quartet', 'peak_event', 'combined', 'combined_event',
        'pooled', 'pooled_event', 'replicate', 'replicate_event')
PRIMARY = 'replicate_event'
DEPTH = 57
SPLITS = ((0, 4, 5), (1, 2, 6))
BINS = np.r_[spectral.ACTIVE, spectral.EDGE]


def replica(periods, indices):
    # Disjoint short periods with matched first and second moments in time.
    t = np.asarray(indices)
    j = np.flatnonzero(np.diff(t) == 1).item()
    part = periods[:, t]
    step = np.angle((part[:, j+1]*part[:, j].conj()).sum(1))
    aligned = part*np.exp(-1j*step[:, None, None]*t[None, :, None])
    delta = np.angle((aligned*aligned.mean(1, keepdims=True).conj()).sum(2))
    step += delta @ (t-3)/14.
    time = t[:, None]+np.arange(20)/20.
    corrected = part*np.exp(-1j*step[:, None, None]*time)
    a = np.fft.fft(corrected.mean(1), axis=1)[:, BINS]
    norm = np.linalg.norm(a, axis=1, keepdims=True)
    if np.any(norm < 1e-10) or not np.isfinite(norm).all():
        raise ValueError('Missing training tones')
    return a/norm


def extract_replica(iq, delay):
    if iq.ndim != 3 or iq.shape[1:] != (2, 256):
        raise ValueError('Expected complete received packets')
    z = iq[:, 0].astype(float)+1j*iq[:, 1]
    periods = z[:, 40+delay:180+delay].reshape(-1, 7, 20)
    a = np.concatenate([replica(periods, idx) for idx in SPLITS], axis=1)
    return np.pad(np.column_stack((a.real, a.imag)), ((0, 0), (0, 248)))


def extract(raw, restored, encoder):
    return np.concatenate((relative.extract(raw, restored, encoder),
                           extract_replica(raw, 24)[:, None], extract_replica(restored, 0)[:, None]),
                          axis=1).astype('f')


def blocks(v):
    z = (v[:, :36].astype(float)+1j*v[:, 36:72].astype(float)).reshape(len(v), 2, 18)
    a, b = z[..., :12], z[..., 12:]
    def outer(left):
        c = (left[..., None]*a[..., None, :].conj()).reshape(len(v), 2, -1)
        return np.concatenate((c.real, c.imag), axis=2)
    return (abs(a)**2, outer(a), outer(b))


def distances(a, b):
    # The correction is exactly the average of the two independent split pairings.
    q, r = a.mean(1), b.mean(1)
    pooled = (q*q).sum(1)[:, None]+(r*r).sum(1)-2*(q @ r.T)
    nq = .25*((a[:, 0]-a[:, 1])**2).sum(1)
    nr = .25*((b[:, 0]-b[:, 1])**2).sum(1)
    return pooled, pooled-nq[:, None]-nr


def evidence(q, bank):
    c, k = bank.shape[:2]
    groups = [[], []]
    for p in (-2, -1):
        for a, b in zip(blocks(q[:, p]), blocks(bank[:, :, p].reshape(c*k, 320))):
            for arm, d in enumerate(distances(a, b)):
                samples = d.reshape(len(q), c, k)
                groups[arm].extend((samples.mean(2), np.median(samples, axis=2)))
    return np.stack(groups[0]+groups[1], axis=-1), np.empty((len(q), 0))


def source_fit(x, rx, day, y, table):
    return crossfield.source_fit(x, rx, day, y, table, measure=evidence, arms=ARMS)


class Replicates(window.Windows):
    depth, width, version = DEPTH, 139, VERSION

    @staticmethod
    def predict(q, bank, params):
        return crossfield.heads(q, bank, params, measure=evidence)


class Membership(BaseMembership):
    space, version, depth, arms, primary, backend = SPACE, VERSION, DEPTH, ARMS, PRIMARY, Replicates

    def identity_scores(self, h, arm):
        return h.reshape(4, -1)[ARMS.index(arm)//2]
