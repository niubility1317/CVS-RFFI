"""Local image and cubic perturbations after projecting out a shared FIR response."""
import numpy as np
from . import spectral, window
from .portable import Membership as BaseMembership
from .response import episodes, optimize_pair


VERSION = 'osr-two-field-tangent-1'
SPACE = 'pamf-f0-2701-r69-stf-ltf-tangent-v1'
ARMS = ('quartet', 'peak_event', 'linear', 'linear_event', 'distortion', 'distortion_event',
        'combined', 'combined_event')
PRIMARY = 'combined_event'
DEPTH = 67

# Public IEEE 802.11 legacy fields at 25 Msps. L-LTF DC omitted, tones -26..-1,1..26.
SHORT = np.array([1,-1,1,-1,-1,1,-1,-1,1,1,1,1])
LONG = np.array([1,1,-1,-1,1,1,-1,1,-1,1,1,1,1,1,1,-1,-1,1,1,-1,1,-1,1,1,1,1,
                 1,-1,-1,1,1,-1,1,-1,1,-1,-1,-1,-1,-1,1,1,-1,-1,1,-1,1,-1,1,1,1,1])


def ideal(n, long):
    tones = np.r_[-26:0,1:27] if long else 4*np.r_[-6:0,1:7]
    coeff = LONG/np.sqrt(52) if long else SHORT*(1+1j)/np.sqrt(24)
    return np.exp((2j*np.pi/80)*(np.asarray(n)[...,None]-(240 if long else 0))*tones)@coeff


def cubic(n, long):
    # Evaluate on a fine grid before retaining only the nominal in-band tones.
    t = np.arange(320)/4
    z = ideal(t, long)
    spectrum = np.fft.fft(z*abs(z)**2)/len(t)
    active = np.arange(-26, 27)
    return np.exp((2j*np.pi/80)*np.asarray(n)[..., None]*active) @ spectrum[active]


LAGS = np.arange(-5, 6)
TAIL = np.arange(206, 230)
X = np.vstack((ideal(np.arange(20)[:, None] - LAGS, False),
               ideal(TAIL[:, None] - LAGS, True)))
CUBIC = np.vstack((cubic(np.arange(20)[:, None] - LAGS, False),
                   cubic(TAIL[:, None] - LAGS, True)))
INVERSE = np.linalg.pinv(X)
# Truncate weakly excited tap directions for nonlinear derivatives only.
DIRECTION = np.linalg.pinv(X, rcond=.05)
PROJECT = np.eye(len(X)) - X @ INVERSE
BASIS = np.stack([PROJECT @ X.conj(), PROJECT @ CUBIC])
FOURIER = np.exp(-2j*np.pi/80 * np.arange(-26, 27)[:, None]*LAGS)


def observe(iq, delay):
    if iq.ndim != 3 or iq.shape[1:] != (2, 256) or not np.isfinite(iq).all():
        raise ValueError('Expected one finite 25 MHz observation per row')
    z = iq[:, 0].astype(float) + 1j*iq[:, 1]
    t = z[:, 40+delay:180+delay].reshape(-1, 7, 20)
    scale = np.sqrt((abs(t)**2).mean((1, 2)))
    if np.any(scale < 1e-9):
        raise ValueError('Empty short field')
    omega = np.angle((t[:, 1:]*t[:, :-1].conj()).sum((1, 2))) / 20
    y = z * np.exp(-1j * omega[:, None] * np.arange(256)) / scale[:, None]
    short = y[:, 40+delay:180+delay].reshape(-1, 7, 20).mean(1)
    return np.column_stack((short, y[:, TAIL+delay]))


def decompose(y):
    h = y @ DIRECTION.T
    fitted = (y @ INVERSE.T) @ X.T
    err = y - fitted
    # The two tangent columns share the packet's fitted linear propagation.
    v = np.stack([h @ z.T for z in BASIS], axis=-1)
    adj = v.conj().transpose(0, 2, 1)
    gram = adj @ v
    ridge = np.maximum(gram.diagonal(axis1=1, axis2=2).real * .005, 1e-12)
    coeff = np.linalg.solve(gram + ridge[:, None, :]*np.eye(2),
                            adj @ err[:, :, None])[:, :, 0]
    return h, fitted, err, coeff


def descriptors(iq, delay):
    h, fitted, err, coeff = decompose(observe(iq, delay))
    response = h @ FOURIER.T
    power = abs(response)**2
    ref = power.mean(1, keepdims=True)
    u = response / np.sqrt(power + .01*ref + 1e-12)
    curve = u[:, 2:] * u[:, :-2] * u[:, 1:-1].conj()**2
    relative = err * fitted.conj() / (abs(fitted)**2 + .1)
    def split(z):
        return np.column_stack((z.real, z.imag))
    blocks = [np.log((power + .01*ref + 1e-12)/(ref + 1e-12)), split(curve),
              split(coeff[:, 0]), split(coeff[:, 1]), split(relative), np.log(.001+abs(err)**2)]
    return np.stack([np.pad(b, ((0, 0), (0, 320-b.shape[1]))) for b in blocks], axis=1)


def extract(raw, restored, encoder):
    return np.concatenate((spectral.extract(raw, restored, encoder),
                           descriptors(raw, 24), descriptors(restored, 0)), axis=1).astype('f')


def measurements(q, x):
    plain, gaps = spectral.measurements(q[:, :55], x[:, :, :55])
    a, b = q[:, 55:].astype(float), x[:, :, 55:].astype(float)
    dot = np.einsum('nvd,ckvd->nckv', a, b, optimize=True)
    aa = (a*a).sum(-1)[:, None, None, :]
    bb = (b*b).sum(-1)[None]
    dist = np.maximum(aa+bb-2*dot, 0.)
    sim = dot/np.sqrt(np.maximum(aa*bb, 1e-18))
    value = np.stack((np.log1p(dist.mean(2)), np.log1p(dist.min(2)), sim.mean(2)), axis=-1)
    return np.concatenate((plain, value.reshape(len(q), len(x), 36)), axis=2), gaps


def source_fit(x, rx, day, y, table):
    if table.shape != (4, 139):
        raise ValueError('Frozen quartet table required')
    z, target, _ = episodes(x, rx, day, y, measure=measurements)
    true = target[:, None] == np.arange(6)
    weight = np.where(true, .5, .1) / len(target)
    result = np.zeros((4, 175))
    result[0, :138], result[0, -1] = table[3, :138], table[3, -1]
    info = {}
    blocks = np.arange(138, 174).reshape(2, 6, 3)
    for j, cols in enumerate((blocks[:, :2], blocks[:, 2:], blocks), 1):
        result[j], info[ARMS[2*j]] = optimize_pair(z, np.r_[0:138, cols.ravel()], true, weight)
    return dict(table=result), info


def heads(q, x, params):
    z, _ = measurements(q, x)
    w = params['table']
    s = z @ w[:, :-1].T + w[:, -1]
    if not np.isfinite(s).all():
        raise ValueError('Nonfinite comparison')
    return np.moveaxis(s, -1, 0)


class Tangent(window.Windows):
    depth, width, version = DEPTH, 175, VERSION
    predict = staticmethod(heads)


class Membership(BaseMembership):
    space, version, depth, arms, primary, backend = SPACE, VERSION, DEPTH, ARMS, PRIMARY, Tangent

    def identity_scores(self, h, arm):
        return h.reshape(4, -1)[ARMS.index(arm)//2]
