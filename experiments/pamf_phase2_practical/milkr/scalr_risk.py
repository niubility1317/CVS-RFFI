"""SCALR R16. Cross-fitted competing risks at fixed R13 within-group ranks."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from . import scalr_decoupled as d
from . import scalr_gain as g
from . import scalr_persistence as p
from .scalr_actions import folds
from .scalr_oneshot import extract

OLD = g.OLD
# Training factors: actionable identity labels, cohort interactions, harmonic costs.
FACTORS = ('membership', 'actionable', 'cohort', 'conditional_cohort',
           'stage', 'conditional_stage', 'cohort_stage', 'joint')
ARMS = ('parallel', *FACTORS, 'protect', 'release', 'consensus', 'budget', 'full')


def arms(k, n):
    if k != 5:
        raise ValueError('Risk pilot requires K=5')
    return ARMS if n else ('B_R',)


def evidence(core, features, previous_count):
    """The gap is positive for old. Re-evaluate distances on the actual two winners."""
    b = core.anchor.evaluate(features)[0][0]
    l, h, gaps, z, loc, distance, w, cross = p._inputs(core, features, b)
    left, right, _, flip = p._rerank(core, l, h, loc)
    prob = core.models[2].probabilities(g.design(l, h, gaps, z, loc, w, flip))
    gap = np.where(g._credible(prob), gaps['r11'], gaps['stage_veto'])
    a, c = left.argmax(1), right.argmax(1) + OLD
    row = np.arange(len(a))
    white = (w[row, a] - w[row, c]) / core.rule.scales[1]
    contrast = g.r11._contrast(distance, left, right) / core.scale
    pair = core.geometry.margin(cross, a, c)
    reliability = d._margin(left)/core.ranks[0].s - d._margin(right)/core.ranks[1].s
    shared = np.column_stack((np.ones(len(a)), np.tanh(pair), np.tanh(contrast),
                              np.tanh(white), np.tanh(reliability)))
    # Center the cohort contrast under a uniform registered-identity prior.
    # At the first increment all candidates are equally new, so this block is zero.
    if previous_count > OLD:
        older = right[:, :previous_count-OLD].max(1)
        incoming = right[:, previous_count-OLD:].max(1)
        past = (c < previous_count).astype(float) - (previous_count-OLD)/right.shape[1]
        history = np.column_stack((past, past*shared[:, 1], past*shared[:, 2],
                                   np.tanh((older-incoming)/core.ranks[1].s)))
    else:
        history = np.zeros((len(a), 4))
    return left, right, gap, np.column_stack((shared, history))


def held_evidence(core, fixed, previous_count, capture=None):
    """Leave one physical shot per identity out of the entire R13 stack."""
    y, ids = core.source.y, np.asarray(core.source.ids)
    x = np.empty((len(y), 9))
    gap = np.empty(len(y))
    winner, fold = np.empty_like(y), np.empty_like(y)

    def take(rows):
        return {key: value[rows] for key, value in core.features.items()}

    for j, (train, held) in enumerate(folds(y, ids)):
        i, u = train[y[train] < OLD], train[y[train] >= OLD]
        anchor = g.ridge.fit_B(take(i), y[i], ids[i], fixed=fixed)
        joint = g.adapt(anchor.append(take(u), y[u], ids[u]), anchor)
        if not np.array_equal(joint.ids, ids[train]):
            raise ValueError('Reordered physical support')
        inner, _ = g.register(joint, take(train), anchor, fixed)
        l, r, gap[held], x[held] = evidence(inner, take(held), previous_count)
        if capture is not None:
            capture(held, inner, l, r, gap[held], x[held])
        winner[held] = np.where(y[held] < OLD, l.argmax(1), OLD+r.argmax(1))
        fold[held] = j
    return x, gap, y < OLD, winner == y, fold


def residual(x, gap, old, valid, k, flags):
    """Offset logistic risk with equal group mass before masking null outcomes."""
    actionable, cohort, stage = flags
    if stage:
        correct = valid & ((gap >= 0) == old)
        a, b = ((correct[s].sum()+.5)/(s.sum()+1.) for s in (old, ~old))
        allocation = b*b/(a*a+b*b)
    else:
        allocation = .5
    weight = np.where(old, allocation/old.sum(), (1.-allocation)/(~old).sum())
    if actionable:
        weight *= valid
    z = x if cohort else x[:, :5]

    def objective(theta):
        score = gap + z@theta
        loss = weight@(np.logaddexp(0., score)-old*score)
        return loss + (theta@theta)/(2*k), z.T@(weight*(expit(score)-old))+theta/k

    opt = minimize(objective, np.zeros(z.shape[1]), jac=True, method='L-BFGS-B')
    if not opt.success or not np.isfinite(opt.x).all():
        raise FloatingPointError('Competition risk fit: '+opt.message)
    return np.pad(opt.x, (0, x.shape[1]-z.shape[1]))


def budget(gap, update, old, valid, k):
    """Pick a step on held support only. Protect both group recalls and old displacement."""
    def counts(t):
        correct = valid & (((gap+t*update) >= 0) == old)
        return np.array([correct[old].sum(), correct[~old].sum()])

    baseline = counts(0.)
    size = np.array([old.sum(), (~old).sum()])
    best, step = -1., 0.
    for t in np.linspace(0., 1., k+1):
        hits = counts(t)
        # No net old evictions. At most one new support error per K classes.
        if hits[0] < baseline[0] or hits[1] < baseline[1] - size[1]//(k*k):
            continue
        a, b = (hits+.5)/(size+1.)
        value = 2*a*b/(a+b)
        if value > best:  # prefer the smaller change on a tie
            best, step = value, float(t)
    return step


@dataclass(frozen=True)
class Boundary:
    weights: np.ndarray
    deleted: np.ndarray
    step: float

    def evaluate(self, gap, x):
        updates = x@self.weights.T
        outputs = {name: gap+updates[:, i] for i, name in enumerate(FACTORS)}
        delta = updates[:, -1]
        variants = x@self.deleted.T
        stable = np.where(delta >= 0, np.maximum(0., np.minimum(delta, variants.min(1))),
                          np.minimum(0., np.maximum(delta, variants.max(1))))
        outputs.update(protect=gap+np.maximum(delta, 0.), release=gap+np.minimum(delta, 0.),
                       consensus=gap+stable, budget=gap+self.step*delta,
                       full=gap+self.step*stable)
        return outputs


def calibrate(x, gap, old, valid, fold, k):
    weights = np.stack([residual(x, gap, old, valid, k, (i & 1, i & 2, i & 4))
                        for i in range(len(FACTORS))])
    deleted, update = [], np.empty_like(gap)
    for j in range(k):
        keep = fold != j
        coef = residual(x[keep], gap[keep], old[keep], valid[keep], k, (1, 1, 1))
        deleted.append(coef)
        update[~keep] = x[~keep]@coef
    step = budget(gap, update, old, valid, k)
    model = Boundary(weights, np.stack(deleted), step)
    diag = dict(step=step, held_old_win=int((valid & old).sum()),
                held_new_win=int((valid & ~old).sum()), held_null=int((~valid).sum()),
                outer_old_loss=int((valid & old & (gap < 0)).sum()),
                outer_new_loss=int((valid & ~old & (gap >= 0)).sum()),
                crossfit_rms=float(np.sqrt(np.mean(update**2))))
    diag.update({f'joint_{j}': float(v) for j, v in enumerate(weights[-1])})
    return model, diag


@dataclass(frozen=True)
class State:
    core: object
    audit: dict
    previous_count: int
    model: Boundary = None

    @property
    def source(self):
        return self.core.source

    def evaluate(self, features, x, pred):
        if self.model is None:
            return self.core.evaluate(features, x, pred)
        left, right, gap, design = evidence(self.core, features, self.previous_count)
        decisions = dict(parallel=gap, **self.model.evaluate(gap, design))
        return {name: d._compose(left, right, v) for name, v in decisions.items()}


def fit(features, x, pred, y, ids, fixed, previous=None, anchor=None):
    if previous is None:
        core = g.fit(features, x, pred, y, ids, fixed)
        arms(core.source.k, 0)
        return State(core, core.audit, 0)
    if not np.array_equal(features['teacher_probs'], pred):
        raise ValueError('Mismatched support rows')
    src = g.adapt(previous.source.append(features, y, ids), anchor.source)
    merged = {j: np.concatenate((previous.core.features[j], v)) for j, v in features.items()}
    core, _ = g.register(src, merged, anchor.source, fixed)
    held = held_evidence(core, fixed, previous.source.count)
    model, diag = calibrate(*held, src.k)
    return State(core, dict(core.audit, risk=diag), previous.source.count, model)
