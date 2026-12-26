"""Compare within-probe and within-template ranking on identical reference panels."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from . import relative
from .relative import SPACE, DEPTH, extract
from .portable import Membership as BaseMembership


VERSION = 'osr-conditional-rank-1'
ARMS = ('quartet', 'peak_event', 'combined', 'combined_event',
        'within_probe', 'probe_event', 'within_template', 'template_event')
PRIMARY = 'template_event'


def match_rows(classes=6, repeats=48):
    # relative.training_pairs yields (probe TX, alternative TX, paired sample).
    group = [(a, b) for a in range(classes) for b in range(classes) if a != b]
    index = np.arange(len(group)*repeats).reshape(-1, repeats)
    return index[[group.index((b, a)) for a, b in group]].ravel()


def arrange(z, by_template):
    if z.shape != (24*30*48, 2, relative.WIDTH):
        raise ValueError('Expected all 24 six-way source episodes')
    if not by_template:
        return z
    pairs = z.reshape(24, 30*48, 2, -1).copy()
    pairs[:, :, 1] = pairs[:, match_rows(), 1]
    return pairs.reshape(z.shape)


def objective(w, design):
    score = design @ w[:-1] + w[-1]
    pos, neg = score.T
    ordinary = .5*(np.logaddexp(0., -pos)+np.logaddexp(0., neg)).mean()
    ranking = np.logaddexp(0., neg-pos).mean()
    reg = .005*(w[:-1] @ w[:-1])
    diff = expit(neg-pos)
    g = np.column_stack((-.25*expit(-pos)-.5*diff, .25*expit(neg)+.5*diff))/len(pos)
    grad = np.einsum('ij,ijd->d', g, design)
    return .5*(ordinary+ranking)+reg, np.r_[grad+.01*w[:-1], g.sum()]


def source_fit(x, rx, day, y, table):
    if table.shape != (4, 139):
        raise ValueError('Frozen r35 table required')
    # Ensure reciprocal probes align by date, not by packet ID or measured quality.
    for r in np.unique(rx):
        for d in (1, 2, 3):
            seq = [day[(rx == r) & (y == c) & (day != d)] for c in range(6)]
            if not all(np.array_equal(seq[0], other) for other in seq[1:]):
                raise ValueError('Source probe dates misaligned')
    z = relative.source_design(x, rx, day, y, table[0])
    mean = z.mean((0, 1))
    scale = np.maximum(z.std((0, 1)), 1e-5)
    result = np.zeros_like(table)
    result[:2] = table[[0, 3]]
    info = {}
    for i, mode in enumerate((False, True), 2):
        design = arrange((z-mean)/scale, mode)
        fit = minimize(objective, np.zeros(relative.WIDTH+1), args=(design,),
                       method='L-BFGS-B', jac=True)
        if not fit.success or not np.isfinite(fit.x).all():
            raise RuntimeError(str(fit.message))
        result[i, :relative.WIDTH] = fit.x[:-1]/scale
        result[i, -1] = fit.x[-1] - result[i, :relative.WIDTH] @ mean
        s = design @ fit.x[:-1] + fit.x[-1]
        info[ARMS[2*i]] = dict(features=relative.WIDTH, iterations=fit.nit, pairs=len(s),
                                 start=float(np.log(2)), end=float(fit.fun),
                                 source_ordered=float(np.mean(s[:, 0] > s[:, 1])))
    return dict(table=result), info


class Ranked(relative.Relative):
    version = VERSION


class Membership(BaseMembership):
    space, version, depth, arms, primary, backend = SPACE, VERSION, DEPTH, ARMS, PRIMARY, Ranked

    def identity_scores(self, h, arm):
        return h.reshape(4, -1)[ARMS.index(arm)//2]
