"""Finite-support kernel centroids, within-class filtering and physical-fold fusion."""
from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve
from scipy.optimize import minimize

from . import scalr_incremental as ridge
from .scalr_constrained import adapt
from .scalr_complement import _mass
from .scalr_oneshot import extract


METRICS = ('prototype', 'debias', 'shrink_mean', 'whiten', 'whiten_debias', 'whiten_shrink')


def arms(k, n):
    if k != 5:
        raise ValueError('Centroid comparison requires K=5')
    return METRICS + ('full',)


def coefficients(G, y):
    """Each pair (a,b) gives a score k(query,support) @ a + b."""
    C = int(y.max()) + 1
    N = len(y)
    K = N // C
    if K < 2 or not np.all(np.bincount(y) == K):
        raise ValueError('At least two physical rows per class and balanced labels required')
    Y = np.eye(C)[y]
    M = Y/K
    H = np.eye(N) - M @ Y.T
    residual = H @ G @ H
    reg = float(np.trace(residual)/(N-C))
    if reg <= 0 or not np.isfinite(reg):
        raise ValueError('No positive pooled within-class energy')
    # Woodbury form of the regularized inverse within-scatter metric.
    I = np.eye(N)
    W = I - H @ solve(residual + reg*I, H@G, assume_a='pos')
    result, statistics = {}, {}
    for prefix, operator in (('', I), ('whiten_', W)):
        kernel = G @ operator
        covariance = M.T @ kernel @ M
        radius = (np.diag(kernel) @ Y - K*np.diag(covariance))/(K-1)
        noise = np.maximum(radius, 0.)/K
        center = M.mean(1, keepdims=True)
        centered = M - center
        signal = np.diag(centered.T @ kernel @ centered)
        # Correct for using the empirical grand mean, shared by all classes.
        bias = (1.-2./C)*noise + noise.sum()/C**2
        keep = np.clip(1.-bias/np.maximum(signal,1e-12),0.,1.)
        scale = 2.*np.sum(signal)/(C-1)
        if not np.isfinite(scale) or scale <= 1e-12:
            raise ValueError('Unresolved centroid geometry')
        statistics[prefix+'noise'] = noise.tolist()
        statistics[prefix+'keep'] = keep.tolist()
        for name in ('prototype','debias','shrink_mean'):
            means = center+centered*keep if name=='shrink_mean' else M
            a = 2.*operator @ means
            b = -np.diag(means.T @ kernel @ means)
            if name=='debias':
                b = b + noise
            label = (prefix+name if not prefix else
                     {'prototype':'whiten','debias':'whiten_debias','shrink_mean':'whiten_shrink'}[name])
            result[label] = (ridge._readonly(a/scale), ridge._readonly(b/scale))
    return result, statistics


@dataclass(frozen=True)
class Metric:
    reference: ridge.State
    coefficients: dict

    def evaluate(self, features, *, normalized=None):
        ref = self.reference
        views = ridge._views(features,[e.spec for e in ref.experts]) if normalized is None else normalized
        prior = ridge._prior(features['teacher_probs'],ref.gate,ref.count)
        z = np.zeros_like(prior)
        innovation = np.zeros_like(prior)
        mixture = np.zeros((len(z),len(ref.y)))
        last = None
        for e, pair in zip(ref.experts, ref.weights.reshape(-1,2), strict=True):
            key = e.spec[:2],e.tau
            if key != last:
                cross, _, _ = ridge._pair(views,ref.views,e.spec,e.tau)
                last = key
            mixture += pair.sum()*cross
            a, b = np.split(cross@e.alpha+e.intercept,2,axis=1)
            z += pair[0]*a + pair[1]*(b+prior)
            innovation += pair[1]*(b+prior-a)
        outputs = dict(reference=z)
        for key,(a,b) in self.coefficients.items():
            h = mixture@a+b
            outputs[key] = h-h.mean(1,keepdims=True)+1/ref.count+innovation
        return outputs


def metric(ref):
    weights = ref.weights.reshape(-1,2).sum(1)
    I = np.eye(len(ref.y))
    G = sum(w*(e.factor@e.factor.T - e.spec[2]*I)
            for w,e in zip(weights,ref.experts,strict=True))
    params, audit = coefficients(G, ref.y)
    return Metric(ref,params), audit


def _learn(features, ref, fixed):
    y = ref.y
    ids = np.asarray(ref.ids)
    bank = {key: np.empty((len(y),ref.count)) for key in ('reference',)+METRICS}
    def take(rows):
        return {k:a[rows] for k,a in features.items()}
    for train, held in ridge.folds(y,ref.ids):
        old = train[y[train]<ridge.OLD]
        new = train[y[train]>=ridge.OLD]
        b = ridge.fit_B(take(old),y[old],ids[old],fixed=fixed)
        fitted = adapt(b.append(take(new),y[new],ids[new]),b) if len(new) else b
        scores = metric(fitted)[0].evaluate(take(held))
        for name in bank:
            bank[name][held] = scores[name]
    root = bank['reference']
    w = np.sqrt(_mass(y))[:,None]
    residual = (w*(np.eye(ref.count)[y]-root)).ravel()
    X = np.column_stack([(w*(bank[key]-root)).ravel() for key in METRICS])
    G = X.T @ X
    G += np.diag(np.diag(G))/ref.k
    rhs = X.T@residual
    def objective(v):
        return .5*v@G@v - rhs@v, G@v-rhs
    result = minimize(objective, np.zeros(len(rhs)), method='SLSQP', jac=True,
                      bounds=[(0.,1.)]*len(rhs),options={'ftol':1e-12,'maxiter':200},
                      constraints={'type':'ineq','fun':lambda v:1-v.sum(),'jac':lambda v:-np.ones_like(v)})
    if not result.success or not np.isfinite(result.x).all():
        raise FloatingPointError('OOF metric correction: '+result.message)
    value = result.x.clip(0,1)
    return ridge._readonly(value/max(1.,value.sum()))


@dataclass(frozen=True)
class State:
    source: ridge.State
    features: dict
    head: Metric
    weights: np.ndarray
    audit: dict

    def evaluate(self, features, x, p):
        scores = self.head.evaluate(features)
        z = scores.pop('reference')
        scores['full'] = z + sum(w*(scores[key]-z) for w,key in zip(self.weights,METRICS))
        return scores


def fit(features, x, p, y, ids, fixed, previous=None, anchor=None):
    if not np.array_equal(features['teacher_probs'],p):
        raise ValueError('Wrong old-head probability rows')
    if previous is None:
        source = ridge.fit_B(features,y,ids,fixed=fixed)
    else:
        source = adapt(previous.source.append(features,y,ids),anchor.source)
        features = {key:np.concatenate((previous.features[key],v)) for key,v in features.items()}
    if source.k!=5:
        raise ValueError('Require K=5')
    model, audit = metric(source)
    weights = _learn(features,source,fixed)
    audit.update(weights=dict(zip(METRICS,weights.tolist())),reference_mass=1.-float(weights.sum()),
                 physical_rows=len(source.y),query_fit=False)
    return State(source,features,model,weights,audit)
