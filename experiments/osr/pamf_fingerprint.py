"""Frozen PAMF readout and support-only membership / nominated-device verification."""
import numpy as np

from . import band_span as band, named_support as prior, named_views as views
from . import partial_identity as partial, six_response as six

VERSION = 'pamf-head-fingerprint-v1'
SPACE = six.SPACE + '-head-fingerprint-c8-v1'
# Per path: native, parallel, residual, three separate SIG means, PA mean.
WIDTH = 3 * 160 + 3 * 112 + 160
ROWS = (2 * WIDTH + 319) // 320
DEPTH = six.DEPTH + ROWS
FEATURES = ('native', 'head', 'residual', 'split', 'res_sig', 'res_sig_pa',
            'sig', 'pa', 'sig0', 'sig1', 'sig2')
CLAIMS = ('linear_link', *FEATURES, 'extended', 'fp_member', 'fp_claim',
          'fp_static', 'fp_dual')
ARMS = (*prior.ARMS[:5], *CLAIMS)
PRIMARY = 'fp_dual'


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1.e-12)


def decompose(z, weight):
    if (weight.shape != (6, 160) or z.ndim != 2 or z.shape[1] != 160
            or not np.isfinite(weight).all() or not np.isfinite(z).all()):
        raise ValueError('Expected native 160-D PAMF features and six cosine rows')
    w = unit(weight.astype(float))
    _, s, vt = np.linalg.svd(w, full_matrices=False)
    basis = vt[s > s[0] * 160 * np.finfo(float).eps]
    if not len(basis):
        raise ValueError('Empty head space')
    parallel = (z @ basis.T) @ basis
    residual = z - parallel
    if np.max(np.abs(residual @ w.T)) > 1.e-9:
        raise ValueError('Inconsistent head projection')
    return parallel, residual, len(basis)


def encode(reader, iq, device, batch):
    from experiments.pamf_phase2_practical.fast_transfer import to_numpy
    f, core = six.encode(reader, iq, device, batch)
    weight = to_numpy(reader.core.id_backbone.cls_head.weight, np.float32)
    z = unit(f['z_id'][:, :160].astype(float))
    para, res, rank = decompose(z, weight)
    if len(iq) == 2:
        print('PAMF_SPLIT', rank, 160-rank, 'max_null_logit',
              float(abs(res @ unit(weight.astype(float)).T).max()), flush=True)
    sig = f['sig_views'].reshape(len(iq), 3, 224)[:, :, :112]
    pa = f['pa_local'][:, :160]
    extra = np.column_stack((z, unit(para), unit(res), unit(sig).reshape(len(z), -1), unit(pa)))
    return f, np.column_stack((core, extra.astype('f')))


def extract(raw, restored, encoder):
    extra = []
    def split(iq, recovered):
        mapped, native, values = encoder(iq, recovered)
        extra.append(values[:, -WIDTH:])
        return mapped, native, values[:, :-WIDTH]
    original = six.extract(raw, restored, split)
    padded = np.pad(np.column_stack(extra), ((0, 0), (0, ROWS*320-2*WIDTH)))
    return np.concatenate((original, padded.reshape(len(raw), ROWS, 320)), axis=1)


def components(x):
    if x.ndim != 3 or x.shape[1:] != (DEPTH, 320):
        raise ValueError('Wrong fingerprint space')
    v = x[:, -ROWS:].reshape(len(x), -1)[:, :2*WIDTH].reshape(len(x), 2, WIDTH).astype(float)
    return [a.reshape(len(x), -1) / np.sqrt(2.) for a in
            np.split(v, [160, 320, 480, 592, 704, 816], axis=2)]


def mixtures(k):
    z, p, r, a, b, c, pa = k
    sig = (a+b+c)/3.
    return np.stack((z, p, r, (p+r)/2., (r+sig)/2., (r+sig+pa)/3., sig, pa, a, b, c))


def grams(q, bank):
    a = q[:, :six.DEPTH]
    core = six.grams(a, a if q is bank else bank[:, :six.DEPTH])
    u = components(q)
    v = u if q is bank else components(bank)
    cross = mixtures([x @ y.T for x, y in zip(u, v, strict=True)])
    diag = mixtures([(x*x).sum(1) for x in u])
    return np.concatenate((core[0], cross)), np.concatenate((core[1], diag))


def evidence(z):
    if z.ndim != 3 or z.shape[1] != 6 + len(FEATURES) or not np.isfinite(z).all():
        raise ValueError('Incomplete query evidence')
    # Use exactly the R99 common competitor for the original six response fields.
    old = views.pairs(z[:, :6])[1]
    # For the three extra fields, use each proposed name and its strongest rival.
    extra = z[:, [8, 12, 13]]
    claim = extra.transpose(0, 2, 1)
    from .named_proxy import rivals
    other = np.stack([rivals(v) for v in extra.transpose(1, 0, 2)], axis=2)
    joint = np.concatenate((old, claim, other), axis=2)
    # Membership can use any device, even if a different one was nominated.
    best = extra.mean(1).argmax(1)
    member = joint[np.arange(len(z)), best]
    return z[:, 6:].max(2), joint, member


def calibrate(K):
    n = K.shape[1] // 5
    ix = np.arange(n*5).reshape(n, 5)
    positives, negatives, correct, wrong = [], [], [], []
    for f in range(5):
        q = ix[:, f]
        train = np.delete(ix, f, axis=1)
        for i in range(n):
            keep = np.arange(n) != i
            s = train[keep].ravel()
            z = partial.responses(band.fit(K[:, s][:, :, s], 4),
                                  K[:, q][:, :, s], K[:, q, q])
            peaks, joint, member = evidence(z)
            # The original PAMF proxy is available inside a support-only episode.
            nominated = joint[np.arange(n), z[:, 1].argmax(1)]
            obs = np.column_stack((peaks, nominated, member))
            positives.append(obs[keep])
            negatives.append(obs[i])
            block = joint[keep]
            idx = np.arange(n-1)
            correct.append(block[idx, idx])
            alt = z[keep, 1].copy()
            alt[idx, idx] = -np.inf
            wrong.append(block[idx, alt.argmax(1)])
    a, b = np.concatenate(positives), np.stack(negatives)
    d = len(FEATURES)
    peak = np.stack([views.fit_views(a[:, j:j+1], b[:, j:j+1], n) for j in range(d)])
    extended = views.fit_views(a[:, d:d+18], b[:, d:d+18], n)
    member = views.fit_views(a[:, -18:], b[:, -18:], n)
    # Equal mass for the strongest wrong known claim and the held-device claim.
    impostors = np.concatenate((np.concatenate(wrong), np.repeat(b[:, d:d+18], n-1, axis=0)))
    claim = views.fit_views(np.concatenate(correct), impostors, n)
    return peak, np.stack((extended, member, claim))


def rules(params, n):
    return (params[f'joint_{n}'], params[f'peak_fp_{n}'],
            params[f'dual_fp_{n}'], params['dual_fp_6'])


def llr(x, model):
    return x @ model[:-2] + model[-2]


def all_claims(base, z, rule):
    ref, peak, dual, frozen = rule
    scores, x, m = evidence(z)
    old = base[:, None] + .5*llr(x[:, :, :12], ref)
    standalone = scores*peak[:, 0] + peak[:, 1]
    ext = base[:, None] + .5*llr(x, dual[0])
    member = base[:, None] + .5*llr(m, dual[1])[:, None]
    candidate = base[:, None] + .5*llr(x, dual[2])
    static = base[:, None] + .25*(llr(m, frozen[1])[:, None] + llr(x, frozen[2]))
    return np.concatenate((old[:, :, None],
        np.broadcast_to(standalone[:, None, :], (*old.shape, len(FEATURES))),
        np.stack((ext, np.broadcast_to(member, old.shape), candidate, static,
                  (member+candidate)/2.), axis=2)), axis=2)


def recompute(base, z, rule, pred):
    return np.column_stack((base, prior.lookup(all_claims(base, z, rule), pred, width=len(CLAIMS))))


class Fingerprint(views.Views):
    version, depth = VERSION, DEPTH
    kernel = staticmethod(grams)

    def fit_nomination(self):
        n = len(self.x)
        for prefix, item in zip(('proxy', 'count', 'six', 'joint'),
                                views.calibration(self.gram[:6]), strict=True):
            self.params[f'{prefix}_{n}'] = item
        self.params[f'peak_fp_{n}'], self.params[f'dual_fp_{n}'] = calibrate(self.gram)

    @classmethod
    def load(cls, path):
        state = super().load(path)
        with np.load(path, allow_pickle=False) as f:
            for n in state.counts:
                for key, shape in [('peak_fp', (len(FEATURES), 3)), ('dual_fp', (3, 20))]:
                    v = f[f'{key}_{n}']
                    if v.shape != shape or not np.isfinite(v).all():
                        raise ValueError('Invalid fingerprint calibration')
                    state.params[f'{key}_{n}'] = v
        return state


class Membership(views.Membership):
    version, backend, space, depth = VERSION, Fingerprint, SPACE, DEPTH
    claim_arms, claim_primary = CLAIMS, PRIMARY
    claim_rule = staticmethod(all_claims)
    claim_parameters = staticmethod(rules)


def bind_run(root, cfg):
    prior.bind_run(root, cfg, arms=ARMS, controls=(0, 1, 2, 3, 4), space=SPACE)


def verify_bound(folder, n, gate, pred):
    prior.verify_bound(folder, n, gate, pred, claim_rule=all_claims, assemble=recompute,
                       parameters=rules)
