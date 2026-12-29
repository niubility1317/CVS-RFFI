"""Use the change induced by restoration as a control variate on the same packet."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.linalg import solve

from .scalr_native_refresh import BASE
from .scalr_pagr_fusion import Dual
from .scalr_paired_metric import Transfer, Metric, labels, selections, views
from .scalr_subband import gram, normalize
from .scalr_wave import kernels


ADDED = ('res_direct', 'res_plain', 'res_anchor', 'res_free', 'res_new',
         'metric_plain', 'metric_res', 'before0', 'after0', 'before1', 'after1', 'res_paired')
ARMS = (*BASE, *ADDED)


def unit(x):
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    if np.any(norm < 1.e-12) or not np.isfinite(norm).all():
        raise ValueError('Degenerate PAMF representation')
    return x/norm


def physical(x, bank):
    # Only original IQ. All four component kernels have unit diagonal.
    return (kernels(x, bank).sum(0) + gram(x, bank).sum(0))/4


def paired_vectors(raw, restored):
    if raw.shape != restored.shape or raw.ndim != 3:
        raise ValueError('Incompatible raw and restored PAMF branches')
    def vector(x):
        n, b, d = x.shape
        return unit(x.reshape(n*b, d)).reshape(n, b*d)/np.sqrt(b)
    r, p = vector(raw), vector(restored)
    return r, (r+p)*.5, r-p


def centered(x, y):
    _, code, counts = np.unique(y, return_inverse=True, return_counts=True)
    membership = np.eye(len(counts))[code]
    return x-membership@((membership.T@x)/counts[:, None])


@dataclass(frozen=True)
class Regression:
    left: np.ndarray
    right: np.ndarray
    gain: float
    held_reduction: float

    @classmethod
    def fit(cls, mid, change, y, donor):
        if (len(y) != len(change) or mid.shape != change.shape or donor.dtype != bool
                or not np.array_equal(donor, np.isin(y, y[donor]))):
            raise ValueError('Whole donor devices required')
        group = y[donor]
        ids, counts = np.unique(group, return_counts=True)
        if len(ids) < 2 or counts.min() < 2:
            raise ValueError('Need repeated packets from at least two devices')
        e = centered(change[donor], group)
        t = centered(mid[donor], group)
        k = e@e.T
        ridge = np.trace(k)/(len(group)-len(ids))
        if ridge <= 1.e-12:
            return cls(e, np.zeros_like(t), 0., 0.)
        # Block PRESS uses the same ridge for every omitted identity. With a
        # fixed ridge this exactly predicts each block with the other blocks.
        inv = solve(k+ridge*np.eye(len(k)), np.eye(len(k)), assume_a='pos')
        coefficients = inv@t
        prediction = np.empty_like(t)
        for name in ids:
            ix = np.flatnonzero(group == name)
            prediction[ix] = t[ix]-solve(inv[np.ix_(ix, ix)], coefficients[ix], assume_a='pos')
        gain = float(np.clip((prediction*t).sum()/max((prediction**2).sum(), 1.e-12), 0., 1.))
        reduction = 1.-float(((t-gain*prediction)**2).sum()/max((t**2).sum(), 1.e-12))
        return cls(e, coefficients, gain, reduction)

    def correction(self, change):
        return self.gain*((change@self.left.T)@self.right)


@dataclass(frozen=True)
class Space:
    nuisance: Regression
    bank: np.ndarray
    metric: Metric

    @classmethod
    def fit(cls, mid, change, w, y, donor):
        nuisance = Regression.fit(mid, change, y, donor)
        z = unit(mid-nuisance.correction(change))
        return cls(nuisance, z, Metric.fit((2*w+z@z.T)/3, y, donor))

    def evidence(self, mid, change, w):
        z = unit(mid-self.nuisance.correction(change))
        return self.metric.evidence((2*w+z@self.bank.T)/3)


def inside(parent, evidence, *, arrivals_only=False):
    """Preserve the group decision exactly, including the parent's absolute maxima."""
    z = parent+.25*normalize(evidence)
    out = parent.copy()
    for region in (slice(0, 6), slice(6, None)):
        if (region.start == 0 and arrivals_only) or region.start == parent.shape[1]:
            continue
        block = z[:, region]
        out[:, region] = (block-block.max(1, keepdims=True))+parent[:, region].max(1, keepdims=True)
    if parent.shape[1] > 6:
        tied = parent[:, :6].max(1) == parent[:, 6:].max(1)
        out[tied] = parent[tied]
    return out


@dataclass(frozen=True)
class Residual:
    names: tuple
    ids: tuple
    split: str
    x: np.ndarray
    raw: np.ndarray
    mid: np.ndarray
    raw_metric: Metric
    pair_metric: Metric
    spaces: dict

    @classmethod
    def fit(cls, pair, split):
        names, ids, y = labels(pair)
        if (len(names) not in (6, 11, 16, 26) or not np.array_equal(y, np.repeat(np.arange(len(names)), 5))
                or pair.raw.methods[-1].version != 'aligned/S0Q0/'+split):
            raise ValueError('Expect the named K5 R117 prefix')
        x, f, g = Transfer.support(pair)
        raw, mid, change = paired_vectors(f, g)
        w = physical(x, x)
        mask = np.ones(len(x), bool)
        plain = unit(mid)
        first = Metric.fit((2*w+raw@raw.T)/3, y, mask)
        second = Metric.fit((2*w+plain@plain.T)/3, y, mask)
        spaces = {k:Space.fit(mid, change, w, y, use) for k, use in selections(y, 6)}
        return cls(tuple(names), tuple(ids), split, x, raw, plain, first, second, spaces)

    def save(self, path):
        with Path(path).open('xb') as f:
            np.savez_compressed(f, names=self.names, ids=self.ids, split=self.split)

    @classmethod
    def load(cls, path, paired_dir, split):
        with np.load(path, allow_pickle=False) as s:
            pair = Dual.load(paired_dir, len(s['names'])-6)
            names, ids, _ = labels(pair)
            if (tuple(s['names']) != tuple(names) or not np.array_equal(s['ids'], ids)
                    or str(s['split']) != split):
                raise ValueError('Wrong residual registration')
        return cls.fit(pair, split)

    def evaluate(self, a, b, parent, direct):
        x, f, g = views(a, b)
        if parent.shape != direct.shape or parent.shape != (len(x), len(self.names)):
            raise ValueError('Wrong R117 roster')
        raw, mid, change = paired_vectors(f, g)
        w = physical(x, self.x)
        first = self.raw_metric.evidence((2*w+raw@self.raw.T)/3)
        plain = self.pair_metric.evidence((2*w+unit(mid)@self.mid.T)/3)
        e = {k:v.evidence(mid, change, w) for k, v in self.spaces.items()}
        joint = e.pop('joint')
        anchor = e.pop('anchor')
        e.update(res_direct=inside(direct, first), res_plain=inside(parent, plain),
                 res_anchor=inside(parent, anchor), res_free=parent+.25*normalize(joint),
                 res_new=inside(parent, joint, arrivals_only=True), metric_plain=plain,
                 metric_res=joint, res_paired=inside(parent, joint))
        return e, np.linalg.norm(self.spaces['joint'].nuisance.correction(change), axis=1)

    def predict_one(self, a, b, reference):
        if (len(a['observed_iq']) != 1 or tuple(reference['classes']) != self.names
                or not reference['coordinate_version'].startswith('aligned/S0Q0/'+self.split+'/')
                or not reference['coordinate_version'].endswith('/originals117')):
            raise ValueError('Need one packet and matching R117 coordinates')
        values, movement = self.evaluate(a, b, reference['scores'][None], reference['direct'][None])
        scores = values['res_paired'][0]
        order = tuple(sorted(range(len(scores)), key=lambda i:(-scores[i], self.names[i])))
        return dict(classes=self.names, candidate_order=order, winner=self.names[order[0]],
                    scores=scores, direct=values['res_direct'][0], movement=float(movement[0]),
                    distance=np.sqrt((2-2*values['metric_res'][0]).clip(0.)),
                    margin=float(scores[order[0]]-scores[order[1]]),
                    group_margin=float(scores[:6].max()-scores[6:].max()) if len(scores)>6 else None,
                    coordinate_version='aligned/S0Q0/'+self.split+'/residual135', rejection_enabled=False)
