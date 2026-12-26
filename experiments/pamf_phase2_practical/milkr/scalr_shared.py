"""Support-only common covariance, block ridge and causal registration (R18)."""
from dataclasses import dataclass
from time import perf_counter

import numpy as np

from .scalr_incremental import _extend, _solve, _support, _prior
from .support_ridge_prior import fit as reliability

OLD = 6
MODES = ('identity', 'coral', 'old', 'joint', 'old0', 'joint0', 'old1', 'joint1')
RIDGE = .1


def unit(a):
    norm = np.linalg.norm(a, axis=-1, keepdims=True)
    if not np.isfinite(norm).all() or (norm < 1e-12).any():
        raise ValueError('Invalid CCA vector')
    return a / norm


def coordinates(f):
    # Each C4/C8 projection has 64 active coordinates per view. No zero padding.
    blocks = []
    for key in ('C4_', ''):
        sig = f[key+'sig_views'].reshape(-1, 3, 112)
        blocks.extend((sig[:, 0, :64], sig[:, 1, :64], sig[:, 2, :64], f[key+'z_id'][:, :64]))
    return unit(np.stack(blocks, axis=1).astype(np.float64))


def covariance(rows, df):
    """OAS for uncorrelated contrasts; centering within classes removes one df each."""
    d = rows.shape[-1]
    cov = np.einsum('nvi,nvj->vij', rows, rows, optimize=True) / df
    trace = np.trace(cov, axis1=1, axis2=2)
    if (trace <= 1e-13).any():
        raise ValueError('Degenerate covariance')
    sq = (cov**2).sum((1, 2))
    denom = (df + 1 - 2/d) * (sq - trace**2/d)
    rho = np.clip(((1 - 2/d) * sq + trace**2) / np.maximum(denom, 1e-30), 0., 1.)
    return ((1-rho)[:, None, None] * cov * (d/trace)[:, None, None]
            + rho[:, None, None] * np.eye(d)), rho


def power(cov, exponent):
    values, vectors = np.linalg.eigh(cov)
    return (vectors * values[:, None, :]**exponent) @ vectors.transpose(0, 2, 1)


def domain(x, y, mode):
    if mode not in MODES:
        raise ValueError('Unknown adaptation')
    white = np.broadcast_to(np.eye(x.shape[2]), (x.shape[1], x.shape[2], x.shape[2])).copy()
    if mode == 'identity':
        return white, 0, np.ones(len(white))
    if mode == 'coral':
        # Two permitted populations: current marginal and B marginal. No source replay.
        def marginal(a):
            return covariance(a - a.mean(0), len(a)-1)
        b, _ = marginal(x[y < OLD])
        current, rho = marginal(x)
        return power(current, -.5) @ power(b, .5), len(x)-1, rho
    use = (y < OLD) if mode.startswith('old') else np.ones(len(y), bool)
    if mode[-1].isdigit():
        use &= ~((y < OLD) & (y % 2 == int(mode[-1])))
    z, group = x[use], y[use]
    labels, index, counts = np.unique(group, return_inverse=True, return_counts=True)
    df = len(z) - len(labels)
    if not df:
        return white, 0, np.ones(len(white))
    mu = np.zeros((len(labels), *z.shape[1:]))
    np.add.at(mu, index, z)
    cov, rho = covariance(z - (mu / counts[:, None, None])[index], df)
    return power(cov, -.5), df, rho


def project(x, transform):
    z = unit((x.transpose(1, 0, 2) @ transform).transpose(1, 0, 2))
    return (z * np.sqrt(np.array([1, 1, 1, 3]*2) / 12)[None, :, None]).reshape(len(z), -1)


def kernel(sim):
    return .5 * sim + .5 * np.exp(-np.maximum(2 - 2*sim, 0.) / 2)


@dataclass
class Head:
    mode: str
    classes: tuple
    ids: tuple
    x: np.ndarray
    p: np.ndarray
    y: np.ndarray
    transform: np.ndarray
    factor: np.ndarray
    alpha: np.ndarray
    bias: np.ndarray
    df: int
    rho: np.ndarray
    path: str
    version: str

    @property
    def k(self):
        return len(self.y) // len(self.classes)

    @classmethod
    def register(cls, mode, names, x, p, y, ids, path, version, previous=None):
        names = tuple(names)
        if len(set(names)) != len(names) or len(names) < OLD or mode not in MODES:
            raise ValueError('Invalid class table or mode')
        if previous is None:
            if len(names) != OLD or len(y) < OLD or len(y) % OLD:
                raise ValueError('Register B first')
            start, k = 0, len(y)//OLD
        else:
            start, k = len(previous.classes), previous.k
            if (names[:start] != previous.classes or previous.path != path or previous.mode != mode
                    or set(map(str, ids)).intersection(previous.ids) or previous.version == version):
                raise ValueError('Mismatched registration prefix, coordinates or support')
        if len(y) != k*(len(names)-start) or x.shape != (len(y), 8, 64) or start == len(names):
            raise ValueError('Wrong registration extent')
        y, ids = _support({'x': x, 'teacher_probs': p}, y, ids, start, k)
        if previous is not None:
            x, p, y = [np.concatenate((a, b)) for a, b in
                       ((previous.x, x), (previous.p, p), (previous.y, y))]
            ids = previous.ids + ids
        reuse = previous is not None and (mode == 'identity' or mode.startswith('old'))
        w, df, rho = ((previous.transform, previous.df, previous.rho) if reuse
                      else domain(x, y, mode))
        z = project(x, w)
        if reuse:
            cut = len(previous.y)
            a, b = z[:cut], z[cut:]
            factor = _extend(previous.factor, kernel(a @ b.T), kernel(b @ b.T) + RIDGE*np.eye(len(b)))
        else:
            factor = np.linalg.cholesky(kernel(z @ z.T) + RIDGE*np.eye(len(y)))
        prior = _prior(p, reliability(p, y), len(names))
        solution = _solve(None, None, factor, y, prior)
        alpha, bias = (np.mean(np.split(t, 2, axis=-1), axis=0)
                       for t in (solution.alpha, solution.intercept))
        return cls(mode, names, ids, x, p, y, w, factor, alpha, bias, df, rho, path, version)

    def verify_block(self):
        z = project(self.x, self.transform)
        start = perf_counter()
        direct = np.linalg.cholesky(kernel(z @ z.T) + RIDGE*np.eye(len(z)))
        elapsed = perf_counter()-start
        prior = _prior(self.p, reliability(self.p, self.y), len(self.classes))
        solved = _solve(None, None, direct, self.y, prior)
        err = max(float(np.max(np.abs(a-np.mean(np.split(b, 2, axis=-1), axis=0))))
                  for a, b in ((self.alpha, solved.alpha), (self.bias, solved.intercept)))
        if err > 1e-8:
            raise ArithmeticError('Block solve disagrees with batch solve')
        return err, elapsed

    def save(self, path):
        with open(path, 'xb') as file:
            np.savez(file, **vars(self))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as z:
            params = {k: z[k] for k in z.files}
        for k in ('mode', 'df', 'path', 'version'):
            params[k] = params[k].item()
        for k in ('classes', 'ids'):
            params[k] = tuple(params[k].tolist())
        return cls(**params)

    def predict(self, x, p):
        z = project(x, self.transform)
        sim = z @ project(self.x, self.transform).T
        gate = reliability(self.p, self.y)
        scores = kernel(sim) @ self.alpha + self.bias + .5*_prior(p, gate, len(self.classes))
        distance = np.maximum(2 - 2*sim, 0)
        local = np.column_stack([distance[:, self.y == j].min(1) for j in range(len(self.classes))])
        return scores, local


def protect(current, past):
    """Penalize a new winner only in proportion to the previous winner's surviving lead."""
    cut = past.shape[1]
    result = current.copy()
    prefix = current[:, :cut]
    # Distill history contrasts while preserving the current prefix maximum.
    mix = .5 * (prefix + past)
    result[:, :cut] = mix - mix.max(1, keepdims=True) + prefix.max(1, keepdims=True)
    top = np.partition(past, -2, axis=1)[:, -2:]
    support = (past.argmax(1) == prefix.argmax(1)) * (top[:, 1]-top[:, 0])
    result[:, :cut] += (.125 * support)[:, None]
    return result


def predict_one(heads, mapped):
    """Heads in chronological order. A singleton list returns the unprotected solution."""
    x, p = coordinates(mapped), mapped['teacher_probs']
    if len(x) != 1 or len(p) != 1:
        raise ValueError('One observation required')
    scores = None
    for i, state in enumerate(heads):
        if i:
            prev = heads[i-1]
            if (prev.path != state.path or prev.mode != state.mode or
                    state.ids[:len(prev.ids)] != prev.ids or state.classes[:len(prev.classes)] != prev.classes
                    or len(prev.classes) >= len(state.classes)):
                raise ValueError('Invalid state chain')
        raw, distance = state.predict(x, p)
        scores = raw if scores is None else protect(raw, scores)
    head = heads[-1]
    top = np.partition(scores[0], -2)[-2:]
    return dict(classes=head.classes, coordinate_version=head.version, mode=head.mode, path=head.path,
                raw_scores=raw[0], scores=scores[0], local_distances=distance[0],
                group_gap=float(scores[0, :OLD].max()-scores[0, OLD:].max()) if len(head.classes)>OLD else None,
                margin=float(top[1]-top[0]), shrinkage=head.rho, residual_df=head.df)
