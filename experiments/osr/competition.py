"""Fit a list of competing nonmatches as one event, with fixed absolute positives."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logsumexp

from . import relative, ranking
from .relative import SPACE, DEPTH, extract
from .portable import Membership as BaseMembership


VERSION = 'osr-grouped-negative-1'
ARMS = ('quartet', 'peak_event', 'combined', 'combined_event',
        'template_list', 'template_list_event', 'probe_list', 'probe_list_event')
PRIMARY = 'probe_list_event'


def group(z, by_template):
    # All five negatives share the focal template (reciprocal) or the focal probe.
    episodes = ranking.arrange(z, by_template).reshape(24, 6, 5, 48, 2, relative.WIDTH)
    return episodes.transpose(0, 1, 3, 2, 4, 5).reshape(-1, 5, 2, relative.WIDTH)


def objective(w, design):
    scores = design @ w[:-1]+w[-1]
    pos, neg = scores[..., 0], scores[..., 1]
    n, k = neg.shape
    log_mass = logsumexp(neg, axis=1)-np.log(k)
    risk = .5*(np.logaddexp(0., -pos).mean()+np.logaddexp(0., log_mass).mean())
    deriv = np.empty_like(scores)
    deriv[..., 0] = -expit(-pos)
    deriv[..., 1] = np.exp(neg-np.logaddexp(0., log_mass)[:, None])
    deriv *= .5/(n*k)
    g = np.einsum('ijk,ijkd->d', deriv, design)
    return risk+.005*(w[:-1] @ w[:-1]), np.r_[g+.01*w[:-1], deriv.sum()]


def source_fit(x, rx, day, y, table):
    if table.shape != (4, 139):
        raise ValueError('Expected the r35 matching table')
    z = relative.source_design(x, rx, day, y, table[0])
    for r in np.unique(rx):
        for d in (1, 2, 3):
            dates = np.array([day[(rx == r) & (y == c) & (day != d)] for c in range(6)])
            if not np.all(dates == dates[:1]):
                raise ValueError('Mismatched source dates')
    mean, sd = z.mean((0, 1)), np.maximum(z.std((0, 1)), 1e-5)
    result = np.zeros_like(table)
    result[:2] = table[[0, 3]]
    info = {}
    for i, mode in enumerate((True, False), 2):
        design = group((z-mean)/sd, mode)
        fit = minimize(objective, np.zeros(relative.WIDTH+1), args=(design,),
                       method='L-BFGS-B', jac=True)
        if not fit.success or not np.isfinite(fit.x).all():
            raise RuntimeError(str(fit.message))
        weight = fit.x[:-1]/sd
        result[i, :relative.WIDTH], result[i, -1] = weight, fit.x[-1]-weight@mean
        diag = {}
        for j, key in [(True, 'template'), (False, 'probe')]:
            s = group(z, j) @ weight+result[i, -1]
            neg = s[..., 1]
            diag[key+'_win'] = float(np.mean(s[..., 0].mean(1) > neg.max(1)))
            diag[key+'_concentration'] = float(np.mean(np.exp(neg.max(1)-logsumexp(neg, axis=1))))
        info[ARMS[i*2]] = dict(features=relative.WIDTH, iterations=fit.nit, groups=len(design),
                              start=float(np.log(2)), end=float(fit.fun), **diag)
    return dict(table=result), info


class Competitive(relative.Relative):
    version = VERSION


class Membership(BaseMembership):
    space, version, depth, arms, primary, backend = SPACE, VERSION, DEPTH, ARMS, PRIMARY, Competitive

    def identity_scores(self, h, arm):
        return h.reshape(4, -1)[ARMS.index(arm)//2]
