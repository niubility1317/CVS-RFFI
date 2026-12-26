"""Held-field validation of two-channel cross relations, without a classifier."""
import numpy as np

from . import relative, window
from .portable import Membership as BaseMembership
from .response import episodes, optimize_pair

VERSION = 'osr-cross-field-1'
SPACE = 'pamf-f0-2701-r69-stf-cross-field-v1'
ARMS = ('quartet', 'peak_event', 'combined', 'combined_event',
        'scalar_transfer', 'scalar_event', 'cross_transfer', 'cross_event')
PRIMARY = 'cross_event'
DEPTH = 57
WIDTH = relative.WIDTH + 12


def fields(iq, delay):
    """Fit frequency on seven repeated periods. Keep 28 independent samples for testing."""
    if iq.ndim != 3 or iq.shape[1:] != (2, 256) or not np.isfinite(iq).all():
        raise ValueError('Expected finite paired observations')
    z = iq[:, 0].astype(float) + 1j*iq[:, 1]
    train = np.arange(40, 180) + delay
    test = np.arange(202, 230) + delay
    t = z[:, train].reshape(-1, 7, 20)
    w = np.angle((t[:, 1:]*t[:, :-1].conj()).sum((1, 2)))/20
    base = (z[:, train]*np.exp(-1j*w[:, None]*train)).reshape(-1, 7, 20).mean(1)
    scale = np.linalg.norm(base, axis=1, keepdims=True)
    if np.any(scale < 1e-9):
        raise ValueError('Missing periodic training field')
    both = np.column_stack((base, z[:, test]*np.exp(-1j*w[:, None]*test)))/scale
    return np.pad(np.column_stack((both.real, both.imag)), ((0, 0), (0, 224)))


def extract(raw, restored, encoder):
    return np.concatenate((relative.extract(raw, restored, encoder),
                           fields(raw, 24)[:, None], fields(restored, 0)[:, None]), axis=1).astype('f')


def coordinates(z, taps):
    # U = X V diag(1/s). Carry the same filters to the as-yet unused tail.
    lag = np.arange(taps)
    x = z[:, (np.arange(20)[:, None]-lag) % 20]
    tail = z[:, np.arange(24, 48)[:, None]-lag]
    u, s, vh = np.linalg.svd(x, full_matrices=False)
    valid = s > np.maximum(1e-12, s[:, :1]*1e-4)
    if not valid[:, 0].all():
        raise ValueError('Empty short-field subspace')
    inverse = np.divide(1., s, where=valid, out=np.zeros_like(s))
    return u*valid[:, None], (tail @ vh.conj().transpose(0, 2, 1))*inverse[:, None]


def residual(a, b, taps):
    """Two scalar errors per query/support pair. No statistics across queries."""
    x, tx = coordinates(a, taps)
    y, ty = coordinates(b, taps)
    cross = np.einsum('qik,sij->qskj', x.conj(), y, optimize=True)
    u, rho, vh = np.linalg.svd(cross, full_matrices=False)
    p = np.einsum('qtk,qsk->qst', tx, u[..., 0])
    r = np.einsum('stk,qsk->qst', ty, vh[..., 0, :].conj())
    test = (abs(p-r)**2).sum(2)/np.maximum((abs(p)**2+abs(r)**2).sum(2), 1e-12)
    return np.log(1e-6+np.stack((np.maximum(1-rho[..., 0], 0.), test), axis=2))


def evidence(q, bank):
    c, k = bank.shape[:2]
    def unpack(f):
        return f[..., :48].astype(float)+1j*f[..., 48:96]
    a = unpack(q[:, -2:])
    b = unpack(bank[:, :, -2:].reshape(c*k, 2, 320))
    parts = []
    for taps in (1, 5):
        for path in range(2):
            z = residual(a[:, path], b[:, path], taps).reshape(len(q), c, k, 2)
            parts.extend((z.mean(2), z.min(2), np.median(z, axis=2)))
    return np.concatenate(parts, axis=2), np.empty((len(q), 0))


def source_fit(x, rx, day, y, table, *, measure=evidence, arms=ARMS):
    if table.shape != (4, 139) or x.shape[1:] != (DEPTH, 320):
        raise ValueError('Expected frozen relative model and paired preambles')
    ref = relative.source_design(x[:, :55], rx, day, y, table[0])
    scores, labels, _ = episodes(x, rx, day, y, measure=measure)
    # Follow relative.training_pairs order, episode first, then (true, alternate).
    groups = []
    for block, target in zip(scores.reshape(24, 288, 6, 24), labels.reshape(24, 288)):
        for i in range(6):
            for j in range(6):
                if i != j:
                    groups.append(block[target == i][:, [i, j]])
    design = np.concatenate((ref, np.concatenate(groups)), axis=2)
    true = np.broadcast_to(np.array([True, False]), design.shape[:2])
    weight = np.full(true.shape, .5/len(design))
    result = np.zeros_like(table)
    result[:2] = table[[0, 3]]
    info = {}
    for i in range(2):
        ix = np.r_[:relative.WIDTH, relative.WIDTH+12*i:WIDTH+12*i]
        w, info[arms[4+2*i]] = optimize_pair(design, ix, true, weight)
        result[i+2, :WIDTH], result[i+2, -1] = w[ix], w[-1]
    return dict(table=result), info


def heads(q, bank, params, *, measure=evidence):
    table = params['table']
    h, probes, means = relative.observe(q[:, :55], bank[:, :, :55], table[0])
    ref = relative.match_features(h, probes, means)
    extra = measure(q, bank)[0]
    out = [h, ref @ table[1, :relative.WIDTH]+table[1, -1]]
    for i in range(2):
        z = np.concatenate((ref, extra[:, :, i*12:i*12+12]), axis=2)
        out.append(z @ table[i+2, :WIDTH]+table[i+2, -1])
    if not np.isfinite(out).all():
        raise ValueError('Nonfinite cross-relation comparison')
    return np.stack(out)


class CrossField(window.Windows):
    depth, width, version = DEPTH, 139, VERSION
    predict = staticmethod(heads)


class Membership(BaseMembership):
    space, version, depth, arms, primary, backend = SPACE, VERSION, DEPTH, ARMS, PRIMARY, CrossField

    def identity_scores(self, h, arm):
        return h.reshape(4, -1)[ARMS.index(arm)//2]
