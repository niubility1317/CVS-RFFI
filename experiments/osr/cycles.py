"""A periodic-front-end verifier with the same update rules for both radio formats."""
from dataclasses import fields
from pathlib import Path

import numpy as np

from . import frames, frame_margin


VERSION = 'osr-cycle-1'
FEATURES = ('phase', 'shape', 'joint')
ARMS = tuple(f'{name}_{rule}' for name in FEATURES for rule in frame_margin.RULES)
PRIMARY = 'joint_balanced'


def components(x, start, period, repetitions):
    """Carrier increment and delay-invariant spectral shape from a known repeating interval."""
    x = np.asarray(x)
    stop = start + period*repetitions
    if (x.ndim != 2 or not np.iscomplexobj(x) or start < 0 or period < 3 or repetitions < 2
            or x.shape[1] < stop or not np.isfinite(x).all()):
        raise ValueError('Need a finite complex repeating interval')
    a = x[:, start:stop].reshape(len(x), repetitions, period).astype(np.complex128)
    power = np.mean(abs(a)**2, axis=(1, 2))
    if np.any(power == 0):
        raise ValueError('Empty training interval')
    a /= np.sqrt(power)[:, None, None]
    r = (a[:, 1:]*a[:, :-1].conj()).sum((1, 2))
    denom = np.sqrt((abs(a[:, 1:])**2).sum((1, 2))*(abs(a[:, :-1])**2).sum((1, 2)))
    rho = np.divide(r, denom, out=np.zeros_like(r), where=denom>0)
    t = np.arange(period*repetitions).reshape(repetitions, period)/period
    u = np.fft.fft(a*np.exp(-1j*np.angle(rho)[:, None, None]*t), axis=-1)
    mean = u.mean(1)
    error = u.var(1, ddof=1)/repetitions
    p = abs(mean)**2
    mag = np.sqrt(p/np.maximum(p.sum(1, keepdims=True), 1e-20))
    # Soft suppression of the unreliable phase of a weak tone.
    y = mean/np.sqrt(p+error+1e-8*period)
    second = np.roll(y, 1, axis=1)*np.roll(y, -1, axis=1)*y.conj()**2
    return np.column_stack((rho.real, rho.imag)), mag, second*mag


def feature(x):
    x = np.asarray(x)
    if x.ndim!=2 or x.shape[1] not in (256,8192):
        raise ValueError('Expected a batch of 256 or 8192 complex samples')
    layout = (64,20,7) if x.shape[1]==256 else (0,1024,8)
    phase, mag, curvature = components(x,*layout)
    shape = np.column_stack((mag, curvature.real, curvature.imag))
    shape /= np.maximum(np.linalg.norm(shape,axis=1,keepdims=True),1e-12)
    a = np.pad(phase, ((0,0),(0,shape.shape[1])))
    b = np.pad(shape, ((0,0),(2,0)))
    return np.stack((a,b,(a+b)/np.sqrt(2.)), axis=1).astype('f')


class State(frame_margin.State):
    def save(self, path):
        with Path(path).open('xb') as f:
            np.savez(f,version=VERSION,**{k.name:getattr(self,k.name) for k in fields(self)})

    @classmethod
    def load(cls, path):
        with np.load(path,allow_pickle=False) as f:
            if str(f['version'])!=VERSION:
                raise ValueError('Wrong verifier')
            return cls(tuple(f['names'].tolist()), tuple(f['ids'].tolist()), int(f['length']),
                       f['x'],tuple(f['sizes'].tolist()),f['cuts'],f['scales'],f['limits'])

    def verify_one(self, packet, arm=PRIMARY):
        if np.shape(packet)!=(self.length,):
            raise ValueError('Wrong sampling layout')
        margin = float(self.scores(feature(np.asarray(packet)[None]))[0, ARMS.index(arm)])
        return dict(accepted=margin>=0,margin=margin,version=VERSION,arm=arm)


def register(names, ids, iq, previous=None):
    if previous is not None and type(previous) is not State:
        raise ValueError('Do not mix verifier versions')
    s = frames._register(names, ids, iq, previous, feature)
    t = np.zeros((len(s.sizes), 3, len(FEATURES)))
    if previous is not None:
        t[:-1] = previous.limits
        t[-1] = frame_margin.limits(s.x.astype(float), len(previous.names))
    return State(**vars(s), limits=t)
