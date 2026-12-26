"""Short-field evolution of the phase slope across occupied tones in one packet."""
import numpy as np

from . import crossfield, relative, spectral, window
from .portable import Membership as BaseMembership


VERSION = 'osr-stf-slope-1'
SPACE = 'pamf-f0-2701-r69-stf-slope-v1'
ARMS = ('quartet', 'peak_event', 'combined', 'combined_event',
        'even', 'even_event', 'signed', 'signed_event')
PRIMARY = 'signed_event'
DEPTH = 57
T = np.arange(-3., 4.)
Q = T*T-4.


def trajectory(spectrum):
    """Fit common gains and project the remaining phase onto two frequency directions."""
    ref = np.linalg.svd(spectrum, full_matrices=False)[2][:, 0, :]
    power = abs(ref)**2
    products = spectrum*ref[:, None].conj()
    gain = products.sum(-1)
    energy = abs(gain)**2
    floor = energy.mean(1, keepdims=True)
    if np.any(floor < 1e-16):
        raise ValueError('No occupied-tone energy')
    relative_phase = (products*gain[:, :, None].conj()).imag
    relative_phase /= (energy+1e-4*floor)[:, :, None]
    values = []
    for coord in (abs(spectral.ACTIVE), spectral.ACTIVE):
        centered = coord-(power @ coord)[:, None]
        var = (power*centered**2).sum(1)
        slope = (relative_phase*centered[:, None]).sum(-1)/np.maximum(var[:, None], 1e-6)
        values.append(slope)
    return np.stack(values, axis=1)


def fit_time(trace):
    level = trace.mean(2, keepdims=True)
    first = trace @ T/28.
    second = trace @ Q/84.
    rest = trace-level-first[..., None]*T-second[..., None]*Q
    return np.stack((first, second, (rest**2).sum(2)/4.), axis=2)


def motion(iq, delay):
    if iq.ndim != 3 or iq.shape[1:] != (2, 256) or not np.isfinite(iq).all():
        raise ValueError('Expected complete paired packets')
    z = iq[:, 0].astype(float)+1j*iq[:, 1]
    periods = z[:, 40+delay:180+delay].reshape(-1, 7, 20)
    phase = np.angle((periods[:, 1:]*periods[:, :-1].conj()).sum((1, 2)))
    corrected = periods*np.exp(-1j*phase[:, None, None]*np.arange(140).reshape(7, 20)/20)
    tones = np.fft.fft(corrected, axis=2)[:, :, spectral.ACTIVE]
    stats = fit_time(trajectory(tones))
    return np.pad(stats.reshape(len(z), 6), ((0, 0), (0, 314)))


def extract(raw, restored, encoder):
    return np.concatenate((relative.extract(raw, restored, encoder),
                           motion(raw, 24)[:, None], motion(restored, 0)[:, None]), axis=1).astype('f')


def evidence(q, bank):
    a = q[:, -2:, :6].astype(float).reshape(len(q), 2, 2, 3)
    b = bank[:, :, -2:, :6].astype(float).reshape(*bank.shape[:2], 2, 2, 3)
    a, b = a[:, None, None], b[None]
    noise = a[..., 2]+b[..., 2]+1e-10
    err = (a[..., :2]-b[..., :2])**2
    temporal = np.log1p(err*np.array([28., 84.])/noise[..., None])
    dispersion = abs(np.log(a[..., 2]+1e-10)-np.log(b[..., 2]+1e-10))
    feats = np.concatenate((temporal, dispersion[..., None]), axis=-1)
    # Comparison family, path, error, then mean and minimum over support packets.
    pairs = np.stack((feats.mean(2), feats.min(2)), axis=-1)
    z = pairs.transpose(0, 1, 3, 2, 4, 5).reshape(len(q), len(bank), 24)
    return z, np.empty((len(q), 0))


def source_fit(x, rx, day, y, table):
    return crossfield.source_fit(x, rx, day, y, table, measure=evidence, arms=ARMS)


class Slope(window.Windows):
    depth, width, version = DEPTH, 139, VERSION

    @staticmethod
    def predict(q, bank, params):
        return crossfield.heads(q, bank, params, measure=evidence)


class Membership(BaseMembership):
    space, version, depth, arms, primary, backend = SPACE, VERSION, DEPTH, ARMS, PRIMARY, Slope

    def identity_scores(self, h, arm):
        return h.reshape(4, -1)[ARMS.index(arm)//2]
