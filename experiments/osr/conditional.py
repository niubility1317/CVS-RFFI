"""Stage-specific impostor score covariance, fitted only on the enrolled support."""
import numpy as np

from . import admission, relative, spectral, transition
from .relative import DEPTH, SPACE, extract
from .response import episodes, optimize_pair
from .portable import Membership as BaseMembership


VERSION = 'osr-conditional-response-1'
ARMS = ('quartet', 'peak_event', 'combined', 'combined_event',
        'marginal', 'marginal_event', 'conditional', 'conditional_event')
PRIMARY = 'conditional_event'


def null_model(held):
    # held[fold, transmitter, template]. A device's own scores are missing under H0.
    n = held.shape[-1]
    if held.shape != (5, n, n) or n < 3 or not np.isfinite(held).all():
        raise ValueError('Expected five complete registration folds')
    mask = ~np.eye(n, dtype=bool)
    mean = np.where(mask, held, 0.).sum((0, 1))/(5*(n-1))
    err = np.where(mask, held-mean, 0.).reshape(-1, n)
    scale = np.sqrt((err*err).sum(0)/(5*(n-1)))
    if np.any(scale < 1e-9):
        raise ValueError('Degenerate nonmatch scores')
    z = err/scale
    # Zero residual for missing values gives a positive semidefinite Gram matrix.
    corr = z.T @ z/(5*(n-1))
    precision = np.linalg.inv(.5*(corr+np.eye(n)))
    return np.vstack((mean, scale, precision))


def residual(h, model):
    z = (h-model[0])/model[1]
    precision = model[2:]
    return np.stack((z, (z @ precision)/np.sqrt(np.diag(precision))))


class Coordinate:
    fit = staticmethod(null_model)
    project = staticmethod(residual)
    blocks = 1


def removed(held, h, y, geometry=Coordinate):
    """Drop a whole transmitter (all probes and its template) before fitting the null."""
    out = np.full((2, *h.shape), -np.inf)
    for i in np.unique(y):
        keep = np.arange(h.shape[1]) != i
        row = y == i
        part = geometry.fit(held[:, keep][:, :, keep])
        selected = np.ix_(row, keep)
        out[:, selected[0], selected[1]] = geometry.project(h[selected], part)
    return out


def quartet(q, x, table):
    measurements = spectral.measurements(q, x)[0]
    return measurements @ table[0, :138] + table[0, -1]


def source_fit(x, rx, day, y, table, *, geometry=Coordinate, arms=ARMS):
    if table.shape != (4, 139):
        raise ValueError('Expected frozen r35 comparisons')

    def trial(probes, bank):
        held = np.stack([quartet(bank[:, j], np.delete(bank, j, 1), table) for j in range(5)])
        scores = quartet(probes, bank, table)
        return scores, held[None]

    raw, truth, refs = episodes(x, rx, day, y, measure=trial)
    training = []
    for block, label, folds in zip(raw.reshape(24, 288, 6), truth.reshape(24, 288), refs):
        scores = removed(folds, block, label, geometry)
        i = np.arange(len(label))
        scores[:, i, label] = geometry.project(block, geometry.fit(folds))[:, i, label]
        training.append(scores)
    data = np.concatenate(training, axis=1)
    true = truth[:, None] == np.arange(6)
    weights = np.where(true, .5, .1)/len(truth)
    fits, info = [], {}
    for arm, scores in zip(arms[4::2], data):
        coef, diag = optimize_pair(scores[..., None], np.array([0]), true, weights)
        if not np.isfinite(coef).all() or coef[0] <= 0:
            raise ValueError('Invalid conditional score orientation')
        fits.append(coef)
        info[arm] = dict(diag, slope=float(coef[0]), intercept=float(coef[1]))
    return dict(table=table, tilt=np.stack(fits)), info


def affine(z, params):
    w = params['tilt']
    return w[:, 0, None, None]*z + w[:, 1, None, None]


def step(z, start, previous, rule, fit=False):
    # Recompute the global boundary, retaining the opening history in its own coordinates.
    margin = transition.pool(z)-rule[0]
    if start == 0:
        return margin
    winner = start+z[:, start:].argmax(1)
    odds = admission.log_odds(z, winner)
    win = z[:, start:].max(1)-z[:, :start].max(1)
    if fit:
        eligible = (margin >= 0) & (win >= 0) & (previous < 0)
        budget = len(z)//50
        cut, free = transition.event_cut(odds, eligible, budget)
        opened = int((eligible & (free | (odds >= cut))).sum())
        if opened > budget:
            raise RuntimeError('Pseudo-unknown opening budget exceeded')
        rule[1:] = (cut, free, len(z), eligible.sum(), budget, opened)
    gate = win if rule[2] else np.minimum(win, odds-rule[1])
    return np.minimum(margin, np.maximum(previous, gate))


def calibrate(held, counts, params, geometry):
    n = counts[-1]
    params[f'null_{n}'] = geometry.fit(held)
    true = affine(geometry.project(held.reshape(-1, n), params[f'null_{n}']), params)
    rules = np.zeros((2, 7))
    rules[:, 0] = [np.quantile(transition.pool(z), .05) for z in true]
    params[f'rule_{n}'] = rules
    if len(counts) == 1:
        return
    old = counts[-2]
    y = np.tile(np.arange(old), 5)
    previous = [None, None]
    for j, size in enumerate(counts):
        # Older snapshots see later entrants as naturally missing identities.
        raw = held[:, :old, :size].reshape(-1, size)
        omitted = removed(held[:, :size, :size], raw, y, geometry)
        for k, z in enumerate(affine(omitted, params)):
            previous[k] = step(z, counts[j-1] if j else 0, previous[k],
                               params[f'rule_{size}'][k], fit=size == n)


class Conditional(spectral.Spectral):
    version = VERSION
    geometry = Coordinate

    @classmethod
    def register(cls, batch, previous=None, params=None):
        if batch.ndim != 4 or batch.shape[1:] != (5, DEPTH, 320) or len(batch) < 2:
            raise ValueError('Need complete five-shot support')
        if previous is None:
            if params is None or params['table'].shape != (4, 139) or params['tilt'].shape != (2, 2):
                raise ValueError('Missing source calibration')
            x, counts, cuts, audit = batch.copy(), [], np.empty((0, 2, 3, 11)), []
        else:
            if params is not None or type(previous) is not cls:
                raise ValueError('Wrong registration state')
            x = np.concatenate((previous.x, batch))
            counts, cuts, audit = previous.counts, previous.cuts, list(previous.audit)
            params = previous.params
        params = dict(params)
        held = np.stack([relative.heads(x[:, j], np.delete(x, j, 1), params)[[0, 3]]
                         for j in range(5)], axis=1)
        rows, diag = [], []
        for k, h in enumerate(held.reshape(2, -1, len(x))):
            threshold = np.zeros(11)
            threshold[0] = np.quantile(transition.pool(h), .05)
            entry, check = admission.fit_entry(h, h, counts, cuts[:, k], threshold[0])
            rows.append(np.stack((threshold, threshold, entry)))
            diag.append(check[1])
        counts = counts+[len(x)]
        calibrate(held[0], counts, params, cls.geometry)
        return cls(x, counts, np.concatenate((cuts, np.array(rows)[None])),
                   np.stack(audit+[diag]), params)

    def scores(self, q):
        direct, joint = relative.heads(q, self.x, self.params)[[0, 3]]
        results = []
        for k, z in enumerate((direct, joint)):
            results.extend((transition.pool(z)-self.cuts[-1, k, 1, 0],
                            admission.history(z, z, self.counts, self.cuts[:, k])[:, 1]))
        previous = [None, None]
        for j, n in enumerate(self.counts):
            current = affine(self.geometry.project(direct[:, :n], self.params[f'null_{n}']), self.params)
            rules = self.params[f'rule_{n}']
            for k, z in enumerate(current):
                previous[k] = step(z, self.counts[j-1] if j else 0, previous[k], rules[k])
        for k, z in enumerate(current):
            results.extend((transition.pool(z)-rules[k, 0], previous[k]))
        return np.column_stack(results), np.column_stack((direct, joint, *current))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as f:
            counts = f['counts'].tolist()
            if (str(f['version']) != cls.version or f['support'].shape != (counts[-1], 5, DEPTH, 320)
                    or f['cuts'].shape != (len(counts), 2, 3, 11)):
                raise ValueError('Wrong conditional state')
            params = dict(table=f['table'], tilt=f['tilt'])
            for n in counts:
                model, rule = f[f'null_{n}'], f[f'rule_{n}']
                if model.shape != (cls.geometry.blocks*n+2, n) or rule.shape != (2, 7):
                    raise ValueError('Incomplete calibration')
                params.update({f'null_{n}': model, f'rule_{n}': rule})
            return cls(f['support'], counts, f['cuts'], f['audit'], params)


class Membership(BaseMembership):
    space, version, depth, arms, primary, backend = SPACE, VERSION, DEPTH, ARMS, PRIMARY, Conditional

    def identity_scores(self, h, arm):
        return h.reshape(4, -1)[ARMS.index(arm)//2]
