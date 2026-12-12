"""Conditional calibration with delete-class sensitivity and stage-consistent rank retention."""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from . import scalr_incremental as ridge
from . import scalr_oneshot as one
from .scalr_constrained import adapt
from .scalr_complement import _risk
from .scalr_readout import fold

OLD = ridge.OLD
extract = one.extract


def arms(k, n):
    if k == 1:
        return ('reference', 'trust', 'stable_prior', 'column_prior')
    if k != 5:
        raise ValueError('Only the paired one- and five-shot settings')
    if not n:
        return ('reference', 'source_kernel', 'shrink')
    names = ('reference', 'membership', 'utility', 'stable', 'local', 'local_stable',
             'harmonic', 'memory', 'full')
    return names + (('session',) if n > 5 else ())


def _strength(signal, variance):
    return float(signal / (signal + variance)) if signal + variance > 0 else 0.


def _prior_params(Q, y, p):
    value = ridge._prior(p, ridge.fit_gate(p, y), max(OLD, int(y.max())+1))[:, :OLD]
    target = (y[:, None] == np.arange(OLD)).astype(float)
    precision = np.trace(Q) / len(y)
    alignment = (target * (Q @ value)).sum(0)
    energy = (value * (Q @ value)).sum(0)
    beta = np.clip((alignment.sum() + .5*precision)/(energy.sum()+precision), 0., 1.)
    per_column = np.clip((alignment + precision*beta)/(energy + precision), 0., 1.)
    return float(beta), per_column


def prior_weights(source):
    Q, _, _ = one.dual(source.experts[0].factor)
    p, y = source.views[1.]['teacher_probs'], source.y
    beta, columns = _prior_params(Q, y, p)
    deleted = []
    for i in range(len(y)):
        keep = np.arange(len(y)) != i
        sub = Q[np.ix_(keep,keep)] - np.outer(Q[keep,i], Q[i,keep]) / Q[i,i]
        deleted.append(_prior_params(sub, y[keep], p[keep])[0])
    variance = float((len(y)-1)*np.var(deleted))
    t = _strength((beta-.5)**2, variance)
    return beta, .5+t*(beta-.5), columns, variance, t


def _center(z):
    return z - z.mean(1, keepdims=True)


def _retention(current, older, y):
    # The inputs are paired outer-held predictions. Remove shared offsets and
    # regularize by the class-to-class variability of the estimated gain.
    q = _center(current)
    d = _center(older) - q
    residual = _center(np.eye(q.shape[1])[y])-q
    norm = float(np.sum(d*d))
    if norm <= 1e-15:
        return 0.
    raw = np.clip(np.sum(d*residual)/norm, 0., 1.)
    per_row = np.sum(2*raw*d*residual-(raw*d)**2, axis=1)
    gains = np.bincount(y, weights=per_row) / np.bincount(y)
    return float(raw * _strength(gains.mean()**2, gains.var(ddof=1)/len(gains)))


def _design(z, cut, scale, local):
    def best(a):
        m = np.partition(a, -2, axis=1)[:, -2:]
        return m[:, 1], m[:, 1]-m[:, 0]
    left, right = z[:, :cut], z[:, cut:]
    o, d = best(left)
    n, e = best(right)
    X = np.column_stack(((o-n)/scale, (d-e)/scale, np.ones(len(z))))
    if local:
        # Zero-sum offsets for both competing identities. Labels never index
        # query-specific parameters; only the two predicted winners do.
        a = np.eye(cut)[left.argmax(1)] - 1/cut
        b = np.eye(right.shape[1])[right.argmax(1)] - 1/right.shape[1]
        X = np.column_stack((X, a, -b))
    return X


@dataclass(frozen=True)
class Boundary:
    cut: int
    scale: float
    weight: np.ndarray
    stability: float
    variance: float
    signal: float

    def shift(self, z, *, shrink=True):
        X = _design(z, self.cut, self.scale, len(self.weight)>3)
        change = (X @ self.weight - X[:, 0]) * self.scale
        return change * (self.stability if shrink else 1.)

    def audit(self):
        return dict(cut=self.cut, scale=self.scale, slope=float(self.weight[0]),
                    margin=float(self.weight[1]), intercept=float(self.weight[2]),
                    local_l2=float(np.linalg.norm(self.weight[3:])),
                    stability=self.stability, signal=self.signal, variance=self.variance)


def boundary(z, y, k, cut=OLD, *, local=False, harmonic=False):
    """Class deletion changes only calibration mass. It is not an unseen-class test."""
    count = z.shape[1]
    if not 2 <= cut <= count-2 or not np.array_equal(np.unique(y), np.arange(count)):
        raise ValueError('Two complete registered groups required')
    old = y < cut
    sign = np.where(old, 1., -1.)
    correct = np.where(old, z[:, :cut].argmax(1), cut+z[:, cut:].argmax(1)) == y
    original = np.where(old, .5/old.sum(), .5/(~old).sum())
    gap = z[:, :cut].max(1) - z[:, cut:].max(1)
    scale = max(float(np.sqrt(original @ (gap**2))), 1e-12)
    X = _design(z, cut, scale, local)
    anchor = np.zeros(X.shape[1])
    anchor[0] = 1.
    penalty = np.full(len(anchor), 1./k)
    if local:
        penalty[3:3+cut] /= cut
        penalty[3+cut:] /= count-cut
    right = z.argmax(1) == y

    def fit(keep):
        no, nn = (keep & old).sum(), (keep & ~old).sum()
        allocation = .5
        if harmonic:
            # Gradient of harmonic recall evaluated at smoothed held recalls.
            a = ((right & keep & old).sum()+.5)/(no+1)
            b = ((right & keep & ~old).sum()+.5)/(nn+1)
            allocation = b*b / (a*a+b*b)
        mass = keep*correct*np.where(old, allocation/no, (1-allocation)/nn)
        def loss(w):
            err = -sign * (X @ w)
            diff = w-anchor
            return (mass @ np.logaddexp(0., err) + .5 * (penalty @ diff**2),
                    X.T @ (-mass * sign * expit(err)) + penalty*diff)
        opt = minimize(loss, anchor, jac=True, method='L-BFGS-B',
                       bounds=[(0.,None),(0.,None)] + [(None,None)]*(len(anchor)-2))
        if not opt.success or not np.isfinite(opt.x).all():
            raise FloatingPointError('Group calibration: '+opt.message)
        return opt.x

    weight = fit(np.ones(len(y), bool))
    signal = float(original @ (X @ (weight-anchor))**2)
    variance = 0.
    for group in (range(cut), range(cut, count)):
        held = np.stack([X @ (fit(y!=c)-anchor) for c in group])
        variance += (len(group)-1)*float(original @ held.var(0))
    return Boundary(cut, scale, ridge._readonly(weight), _strength(signal,variance), variance, signal)


def _crossfit(features, source, fixed):
    """All hyperparameter fits for each row exclude its outer-held physical ID."""
    y = source.y
    ids = np.asarray(source.ids)
    z = np.empty((len(y), source.count))
    scalar = np.empty_like(z)
    def take(mask):
        return {key: value[mask] for key,value in features.items()}
    for train, held in ridge.folds(y, ids):
        old, new = train[y[train]<OLD], train[y[train]>=OLD]
        b = ridge.fit_B(take(old), y[old], ids[old], fixed=fixed)
        current = adapt(b.append(take(new), y[new], ids[new]), b) if len(new) else b
        z[held], scalar[held] = (v[0] for v in current.evaluate(take(held)))
    return z, scalar


def _shift(z, cut, amount):
    result = z.copy()
    result[:, :cut] += amount[:, None]
    return result


def _match_peak(z, reference):
    return z-z.max(1, keepdims=True)+reference.max(1, keepdims=True)


@dataclass(frozen=True)
class State:
    source: ridge.State
    features: dict
    held: object
    parameters: dict
    audit: dict

    def evaluate(self, features, x, p):
        src, par = self.source, self.parameters
        if src.k == 1:
            e = src.experts[0]
            cross = ridge._pair(ridge._views(features,[e.spec]),src.views,e.spec,e.tau)[0]
            Q, r = par['dual']
            h = cross @ Q + r
            identity = h[:, np.argsort(src.y)]
            delta = ridge._prior(p,src.gate,src.count) - h @ par['prior']
            return {name:identity+value*delta for name,value in par['weights'].items()}
        if src.count == OLD:
            (z,_), (s,_) = src.evaluate(features)
            return dict(reference=z, source_kernel=s, shrink=z+par['shrink']*(s-z))
        z = par['folded'].score(features)
        result = dict(reference=z)
        for arm in ('membership','utility'):
            result[arm] = _shift(z,OLD,par[arm].change(z))
        for arm in ('stable','local','local_stable','harmonic'):
            rule = par['local_stable'] if arm=='local' else par[arm]
            result[arm] = _shift(z, OLD, rule.shift(z, shrink=arm!='local'))
        memory = z.copy()
        cut = par['cut']
        for region, alpha, teacher in par['history']:
            if alpha > 0:
                current = z[:,region]
                prior = teacher.score(features)[:,region]
                memory[:,region] = _match_peak(current+alpha*(prior-current), current)
        result['memory'] = memory
        session = memory.copy()
        if cut>OLD:
            new_scores = z[:,OLD:]
            shift = par['session'].shift(new_scores)
            session[:,OLD:] = _match_peak(_shift(memory[:,OLD:],cut-OLD,shift), new_scores)
            result['session'] = session
        result['full'] = _shift(session,OLD,par['local_stable'].shift(z))
        return result


def fit(features, x, p, y, ids, fixed, previous=None, anchor=None):
    if not np.array_equal(features['teacher_probs'], p):
        raise ValueError('Misaligned old head')
    if previous is None:
        src = ridge.fit_B(features,y,ids,fixed=fixed)
    else:
        src = previous.source.append(features,y,ids)
        if src.k>1:
            src = adapt(src,anchor.source)
        features = {key:np.concatenate((previous.features[key],v)) for key,v in features.items()}
    par, audit = {}, dict(query_fit=False, k=src.k, count=src.count)
    if src.k == 1:
        Q,r,_ = one.dual(src.experts[0].factor)
        prior = ridge._prior(src.views[1.]['teacher_probs'],src.gate,src.count)
        beta,stable,columns,var,t = prior_weights(src)
        par.update(dual=(Q,r), prior=prior, weights=dict(reference=.5, trust=beta,
                   stable_prior=stable, column_prior=np.r_[columns, np.zeros(src.count-OLD)]))
        audit.update(beta=beta, stable_beta=stable, influence_variance=var, stability=t,
                     column_beta=columns.tolist())
        return State(src,features,None,par,audit)
    if src.k!=5:
        raise ValueError('Five shots required for nested rank calibration')
    held, scalar = _crossfit(features,src,fixed)
    if previous is None:
        par['shrink'] = _retention(held,scalar,src.y)
        audit.update(shrink=par['shrink'])
    else:
        cut = previous.source.count
        par.update(folded=fold(src), cut=cut, history=[],
                   membership=_risk(held,src.y,src.k,False), utility=_risk(held,src.y,src.k,True),
                   stable=boundary(held,src.y,src.k),
                   local_stable=boundary(held,src.y,src.k,local=True),
                   harmonic=boundary(held,src.y,src.k,local=True,harmonic=True))
        groups = [(0,OLD,anchor)]
        if cut>OLD:
            groups.append((OLD,cut,previous))
            new = src.y>=OLD
            par['session'] = boundary(held[new,OLD:],src.y[new]-OLD,src.k,cut-OLD,local=True)
        audit.update(history=[])
        for lo,hi,parent in groups:
            mask = (src.y>=lo)&(src.y<hi)
            region = slice(lo,hi)
            prior_rows = (parent.source.y>=lo)&(parent.source.y<hi)
            current_ids = np.asarray(src.ids)[mask]
            if not np.array_equal(current_ids,np.asarray(parent.source.ids)[prior_rows]):
                raise ValueError('Unmatched physical history')
            alpha = _retention(held[mask,region], parent.held[prior_rows,region], src.y[mask]-lo)
            par['history'].append((region,alpha,fold(parent.source)))
            audit['history'].append(dict(lo=lo,hi=hi,alpha=alpha))
        audit.update({key:par[key].audit() for key in ('stable','local_stable','harmonic','session')
                      if key in par})
    return State(src, features, ridge._readonly(held), par, audit)
