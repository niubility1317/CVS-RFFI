"""Prefix-wide, identity-symmetric calibration between direct and paired SCALR."""
from dataclasses import dataclass
import numpy as np
from scipy.linalg import solve
from scipy.special import expit, logsumexp

from .scalr_paired_metric import labels, similarity, normalize


def press(g, y):
    """Deleted-point KRR logits with unpenalized intercept; freeze ridge per support prefix."""
    n = len(y)
    k = np.unique(y, return_inverse=True)[1]
    counts = np.bincount(k)
    if len(counts) < 2 or counts.min() < 2 or g.shape != (n,n):
        raise ValueError('Need several devices with repeated support')
    target = np.eye(len(counts))[k]
    h = np.eye(n)-1/n
    gram = h@g@h
    ridge = .1*np.trace(gram)/(n-1)
    if not np.isfinite(ridge) or ridge <= 1.e-12:
        raise ValueError('Collapsed PAMF coordinates')
    v = solve(gram+ridge*np.eye(n), h, assume_a='pos')
    return target-(v@target)/v.diagonal()[:,None], ridge


def evidence(g, y):
    """Equal identity weighting. Each row predicts its missing support label."""
    scores, _ = press(g, y)
    _, k, count = np.unique(y, return_inverse=True, return_counts=True)
    l = 2*normalize(scores)
    return float(np.mean(np.bincount(k, weights=l[np.arange(len(y)),k]-logsumexp(l,axis=1))/count))


def combine(native, paired, weight):
    return native+weight*(paired-native)


@dataclass(frozen=True)
class Trust:
    previous: object
    logits: np.ndarray
    count: int

    @property
    def weight(self):
        # Allow retreat towards the direct model, never exceed the original paired contribution.
        return min(1., 2*float(expit(np.sqrt(self.count)*(self.logits[1]-self.logits[0]))))

    @classmethod
    def fit(cls, previous, take=None):
        tr = previous.previous.parent
        _, _, y = labels(tr.base)
        return cls.calibrate(previous, tr.enrolled[1:], y, take)

    @classmethod
    def calibrate(cls, previous, features, y, take=None):
        if take is None:
            take = np.ones(len(y), bool)
        if take.dtype!=bool or not np.array_equal(take, np.isin(y, y[take])):
            raise ValueError('The calibration unit is a complete identity')
        q = np.array([evidence(similarity(v[take],v[take]), y[take]) for v in features])
        return cls(previous, q, len(np.unique(y[take])))

    def append(self, names, a, b, y, ids, version):
        return self.fit(self.previous.append(names,a,b,y,ids,version))

    def predict_one(self, a, b):
        out = self.previous.predict_one(a,b)
        s = combine(out['direct'], out['scores'], self.weight)
        vals = np.sort(s)
        p = np.exp(s-logsumexp(s))
        return dict(out, scores=s, coordinate_version=out['coordinate_version']+'/trust102',
                    paired_weight=self.weight, paired_scores=out['scores'],
                    margin=float(vals[-1]-vals[-2]),
                    group_margin=float(s[:6].max()-s[6:].max()) if len(s)>6 else None,
                    entropy=float(-p@np.log(p.clip(1.e-30))))

    def save(self,path):
        tr = self.previous.previous.parent
        names, ids, y = labels(tr.base)
        with path.open('xb') as f:
            np.savez_compressed(f, names=names, ids=ids, y=y, logits=self.logits, count=self.count,
                                version=tr.base.raw.methods[-1].version)

    @classmethod
    def load(cls, path, previous):
        tr = previous.previous.parent
        names, ids, y = labels(tr.base)
        with np.load(path,allow_pickle=False) as d:
            if (not np.array_equal(d['names'],names) or not np.array_equal(d['ids'],ids)
                    or not np.array_equal(d['y'],y) or int(d['count'])!=len(names)
                    or str(d['version'])!=tr.base.raw.methods[-1].version
                    or d['logits'].shape!=(2,) or not np.isfinite(d['logits']).all()):
                raise ValueError('Wrong support prefix or calibration state')
            return cls(previous, d['logits'], int(d['count']))
