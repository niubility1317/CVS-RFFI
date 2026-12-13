"""SCALR R17: winner validity, conditional rank loss and two-sided switch costs."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

from . import scalr_risk as r
from .scalr_oneshot import extract

OLD = r.OLD
ARMS = ('parallel', 'actionable', 'protect', 'r16',
        'rank_only', 'hybrid', 'expected', 'uncertain', 'pooled', 'dual',
        'weak', 'old_only', 'new_only', 'no_valid', 'no_pair', 'full')


def arms(k, n):
    if k != 5:
        raise ValueError('Dual risk requires K=5')
    return ARMS if n else ('B_R',)


def indicators(core, left, right, gap, x):
    """Observable agreement and ambiguity. No statistics across query rows."""
    a = np.tanh(r.d._margin(left)/core.ranks[0].s)
    b = np.tanh(r.d._margin(right)/core.ranks[1].s)
    u = np.tanh(gap)
    votes = x[:, 1:4]
    return np.column_stack((a, b, np.maximum(a, b), np.minimum(a, b), np.abs(u),
                            np.abs(votes), votes*u[:, None], (a-b)*u))


@dataclass(frozen=True)
class Validity:
    mean: np.ndarray
    scale: np.ndarray
    coef: np.ndarray
    intercept: float

    def probability(self, z):
        return expit((z-self.mean)/self.scale@self.coef+self.intercept)


def validity(z, valid, k):
    # Shrink the intercept to the smoothed support prior, including all-null folds.
    center = z.mean(0)
    scale = np.maximum(z.std(0), 1.e-6)
    design = np.column_stack(((z-center)/scale, np.ones(len(z))))
    intercept = float(logit((valid.sum()+.5)/(len(z)+1)))
    def objective(w):
        score = design@w+intercept
        loss = np.mean(np.logaddexp(0., score)-valid*score)
        return loss+w@w/(2*k), design.T@(expit(score)-valid)/len(z)+w/k
    opt = minimize(objective, np.zeros(design.shape[1]), jac=True, method='L-BFGS-B')
    if not opt.success or not np.isfinite(opt.x).all():
        raise FloatingPointError('Validity fit: '+opt.message)
    return Validity(center, scale, opt.x[:-1], intercept+float(opt.x[-1]))


def conditional(x, gap, old, valid, k, pair_fraction):
    """Point loss plus old-vs-new pair loss restricted to identifiable records."""
    design = x[:, :5]
    weight = np.where(old, .5/old.sum(), .5/(~old).sum())*valid
    i, j = np.flatnonzero(old & valid), np.flatnonzero(~old & valid)
    delta = (design[i, None, :]-design[j]).reshape(-1, design.shape[1])
    offset = (gap[i, None]-gap[j]).ravel()
    # Pair contrasts cancel the intercept. Half mass per comparison accounts
    # for the two records; an empty pair set adds no spurious preference.
    mass = .5/(old.sum()*(~old).sum())
    def objective(w):
        yp = gap+design@w
        yd = offset+delta@w
        risk = (1-pair_fraction)*(weight@(np.logaddexp(0., yp)-old*yp))
        risk += pair_fraction*mass*np.logaddexp(0., -yd).sum()
        grad = (1-pair_fraction)*(design.T@(weight*(expit(yp)-old)))
        grad -= pair_fraction*mass*(delta.T@expit(-yd))
        return risk+w@w/(2*k), grad+w/k
    opt = minimize(objective, np.zeros(5), jac=True, method='L-BFGS-B')
    if not opt.success or not np.isfinite(opt.x).all():
        raise FloatingPointError('Conditional rank fit: '+opt.message)
    return opt.x


def benefit(gap, change, probability, k):
    # Expected gain is positive only if the proposed group beats the incumbent.
    s = np.where(gap >= 0., 1., -1.)
    gain = -s*probability*np.tanh((gap+change)/2.)
    # With two wrong winners, pay an abstention cost proportional to the move.
    return gain-(1.-probability)*np.abs(np.tanh(change/2.))/np.sqrt(k)


def thresholds(credit, gap, old, valid, k):
    """Use only harmful held switches. No old losses and <=1 new per K classes."""
    prior = gap >= 0
    masks = (valid & old & prior, valid & ~old & ~prior)
    limits = (0, int((~old).sum())//(k*k))
    result = []
    for mask, allowed in zip(masks, limits):
        harmful = np.sort(credit[mask & (credit > 0)])[::-1]
        result.append(float(harmful[allowed]) if len(harmful)>allowed else 0.)
    return np.array(result)


def choose(gap, proposal, credit, limits, veto):
    threshold = np.where(gap >= 0., limits[0], limits[1])
    change = ((gap >= 0.) != (proposal >= 0.)) & (credit > threshold) & ~veto
    return np.where(change, proposal, gap)


@dataclass(frozen=True)
class Decision:
    k: int
    rank: np.ndarray
    hybrid: np.ndarray
    validity: Validity
    limits: np.ndarray
    without_validity: np.ndarray
    without_pair: np.ndarray
    fragile: np.ndarray
    reserve: object = None

    def compare(self, left, gap, x, z, point):
        p = self.validity.probability(z)
        delta = x[:, :5]@self.hybrid
        proposed = gap+delta
        gain = benefit(gap, delta, p, self.k)
        weak = self.fragile[left.argmax(1)] & (gap >= 0)
        allow = np.zeros_like(weak)
        zero = np.zeros(2)
        pooled = np.repeat(self.limits.max(), 2)
        def decide(limits, veto=allow):
            return choose(gap, proposed, gain, limits, veto)
        # "expected" uses a nonzero move cost: multiplying a sign by a positive
        # probability alone could never distinguish the two rules.
        expected = -np.where(gap >= 0., 1., -1.)*p*np.tanh(proposed/2.)
        outputs = dict(rank_only=gap+x[:, :5]@self.rank, hybrid=proposed,
            expected=choose(gap, proposed, expected, np.full(2, .5/(self.k*len(self.fragile))), allow),
            uncertain=decide(zero), pooled=decide(pooled), dual=decide(self.limits),
            weak=decide(zero, weak), old_only=decide(self.limits, gap >= 0.),
            new_only=decide(self.limits, gap < 0.),
            no_valid=choose(gap, proposed, benefit(gap, delta, 1., self.k), self.without_validity, weak),
            no_pair=choose(gap, gap+point, benefit(gap, point, p, self.k), self.without_pair, weak),
            full=decide(self.limits, weak))
        if self.reserve is not None:
            outputs['r17a'] = outputs.pop('full')
            limits = self.reserve['rms']
            priority = limits / [1., np.sqrt(self.k)]
            outputs.update(smooth_mean=decide(self.reserve['mean']),
                           smooth_shared=decide(np.repeat(limits.max(), 2)),
                           smooth_dual=decide(limits),
                           smooth_old=decide(priority),
                           smooth_point=choose(gap, gap+point, benefit(gap, point, p, self.k),
                                               self.reserve['point']/[1.,np.sqrt(self.k)], weak),
                           full=decide(priority, weak))
        return outputs, p


def learn(x, gap, old, valid, fold, z, y, k, reserve_fn=None):
    rank = conditional(x, gap, old, valid, k, 1.)
    hybrid = conditional(x, gap, old, valid, k, .5)
    model = validity(z, valid, k)
    p, delta, point = np.empty((3, len(y)))
    for j in range(k):
        keep = fold != j
        part = x[keep], gap[keep], old[keep], valid[keep], k
        p[~keep] = validity(z[keep], valid[keep], k).probability(z[~keep])
        delta[~keep] = x[~keep, :5]@conditional(*part, .5)
        point[~keep] = x[~keep, :5]@conditional(*part, 0.)

    def limits(change, prob):
        return thresholds(benefit(gap, change, prob, k), gap, old, valid, k)

    counts = np.bincount(y[old & valid], minlength=OLD)
    fragile = counts < counts.mean()
    reserve = None if reserve_fn is None else reserve_fn(gap,delta,point,p,old,valid,k)
    decision = Decision(k, rank, hybrid, model, limits(delta,p), limits(delta,1.),
                        limits(point,p), fragile, reserve)
    info = dict(cost_old=float(decision.limits[0]), cost_new=float(decision.limits[1]),
                support_valid=float(valid.mean()), support_brier=float(np.mean((p-valid)**2)),
                fragile_count=int(fragile.sum()), hybrid_intercept=float(hybrid[0]),
                support_pred=float(p.mean()))
    info.update({f'old_wins_{j}':int(count) for j,count in enumerate(counts)})
    if reserve is not None:
        info.update({f'{key}_{side}':float(v) for key,limits in reserve.items()
                     for side,v in zip(('old','new'),limits)})
    return decision,info


@dataclass(frozen=True)
class State:
    core: object
    audit: dict
    previous_count: int
    baseline: object = None
    decision: Decision = None

    @property
    def source(self):
        return self.core.source

    def decisions(self, features):
        left,right,gap,x = r.evidence(self.core, features, self.previous_count)
        z = indicators(self.core, left, right, gap, x)
        ref = self.baseline.evaluate(gap,x)
        point = x@self.baseline.weights[1]
        new,p = self.decision.compare(left,gap,x,z,point)
        gaps = dict(parallel=gap, actionable=ref['actionable'], protect=ref['protect'],
                    r16=ref['full'], **new)
        return {name:r.d._compose(left,right,v) for name,v in gaps.items()},p

    def evaluate(self, features, x, pred):
        if self.decision is None:
            return self.core.evaluate(features, x, pred)
        return self.decisions(features)[0]


def fit(features, x, pred, y, ids, fixed, previous=None, anchor=None, *, reserve_fn=None):
    if previous is None:
        base = r.fit(features, x, pred, y, ids, fixed)
        return State(base.core, base.audit, 0)
    if not np.array_equal(features['teacher_probs'], pred):
        raise ValueError('Mismatched support rows')
    src = r.g.adapt(previous.source.append(features, y, ids), anchor.source)
    merged = {j:np.concatenate((previous.core.features[j], v)) for j,v in features.items()}
    core,_ = r.g.register(src, merged, anchor.source, fixed)
    z = np.empty((len(src.y),12))
    def capture(rows, inner, l, h, gap, design):
        z[rows] = indicators(inner,l,h,gap,design)
    held = r.held_evidence(core, fixed, previous.source.count, capture)
    ref,diag = r.calibrate(*held, src.k)
    model,info = learn(*held, z, src.y, src.k, reserve_fn=reserve_fn)
    return State(core, dict(core.audit, risk=diag, dual=info), previous.source.count, ref, model)
