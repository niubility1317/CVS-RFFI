"""IQ-only observations, with independently fitted source calibration per input contract."""

from functools import lru_cache

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.ndimage import uniform_filter1d
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from .observation_window_probe import CONFIG, ScaleMatcher, modes_for


FIXED = {"wisig": 16, "lora": 512}
STRIDE = {"wisig": 4, "lora": 16}
SPECTRAL_WIDTHS = {"wisig": (32, 64, 128), "lora": (128, 256, 512)}
TAP_RADIUS = 4
EPS = 1e-9


def power(x, axis=-1):
    return np.mean(np.abs(x)**2, axis=axis)


def cross(references, query):
    dot = references.conj() @ query
    return dot / np.maximum(np.linalg.norm(references, axis=1) * np.linalg.norm(query), EPS)


def center_offsets(width):
    return np.arange(-width // 2, width // 2)


@lru_cache(maxsize=None)
def matching_layout(side, center):
    spec = CONFIG[side]
    widest = max(spec['scales'])
    half = widest // 2
    donors = np.arange(spec['clean_offset'] + half, spec['length'] - half + 1, STRIDE[side])
    donors = donors[np.abs(donors - center) >= widest]
    core = center_offsets(spec['core'])
    check = core[np.arange(len(core)) % 4 == 1]
    hidden = core[np.arange(len(core)) % 4 == 3]
    layout = []
    for width in spec['scales']:
        offsets = center_offsets(width)
        fit = offsets[~np.isin(offsets, np.r_[check, hidden])]
        layout.append((width, donors[:, None] + fit, center + fit))
    return donors, tuple(layout), check, hidden


def matching_evidence(y, side):
    """Same donor bank and independent common check points at every scale."""
    spec = CONFIG[side]
    packet = (y / np.sqrt(max(float(power(y)), EPS))).astype(np.complex128)
    legacy = [ScaleMatcher(packet, width, spec['clean_offset']) for width in spec['scales']]
    features, anchors, legacy_records = [], [], []
    for center in spec['centres']:
        donors, layout, check, _ = matching_layout(side, center)
        nearby = np.argsort(np.abs(donors - center), kind='stable')[:4]
        q_check = packet[center + check]
        f, a = [], []
        for width, refs, query in layout:
            fit = cross(packet[refs], packet[query])
            top = np.argsort(-np.abs(fit), kind='stable')[:4]
            keep = np.r_[top, nearby]
            candidates = donors[keep]
            r_check = packet[candidates[:, None] + check]
            verify = cross(r_check, q_check)
            phase = fit[keep] * verify.conj()
            disagreement = np.angle(phase)
            level = np.log(np.maximum(power(r_check), EPS) / max(float(power(q_check)), EPS))
            hops = (candidates - center) / spec['length']
            f.append(np.column_stack((np.abs(fit[keep]), np.abs(verify), np.cos(disagreement),
                                      np.abs(level), np.abs(hops), hops, np.full(len(keep), np.log2(width)),
                                      np.full(len(keep), center / spec['length']))))
            a.append(np.column_stack((candidates, np.full(len(keep), width), np.angle(fit[keep]),
                                      disagreement)))
        features.append(np.concatenate(f))
        anchors.append(np.concatenate(a))
        fit, checked = zip(*(item.read(packet, center) for item in legacy), strict=True)
        legacy_records.append((fit[1], checked[1], max(checked, key=lambda row: row[2]),
                               *(row for i, row in enumerate(checked) if i != 1)))
    return np.asarray(features), np.asarray(anchors), np.asarray(legacy_records)


def calibrated_matches(y, side, quality_model):
    evidence, links, legacy = matching_evidence(y, side)
    return match_choices(side, quality_model, evidence, links, legacy)


def match_choices(side, quality_model, evidence, links, legacy):
    trust = quality_model.predict(evidence.reshape(-1, evidence.shape[-1])).reshape(evidence.shape[:2])
    own = np.broadcast_to(np.arange(evidence.shape[1]) % 8 < 4, trust.shape)
    fixed = links[..., 1] == FIXED[side]
    near = fixed & ~own
    common = np.minimum(evidence[..., 0], evidence[..., 1])

    def select(score, eligible):
        i = np.argmax(np.where(eligible, score, -np.inf), axis=-1)
        rows = np.arange(len(i))
        return np.column_stack((links[rows, i], np.clip(score[rows, i], 0, 1)))

    center = list(CONFIG[side]['centres'])
    records = dict(common_fixed=select(common, fixed & own), learned_fixed=select(trust, fixed & own),
                   adaptive=select(trust, own), near_only=select(trust, near))
    for i, name in enumerate(modes_for(CONFIG[side])):
        records[f'prior_{name}'] = np.column_stack((legacy[:, i, :2], np.full((len(center), 2), np.nan), legacy[:, i, 2]))
    return records


def fit_regressor(x, y):
    return HistGradientBoostingRegressor(max_iter=120, max_leaf_nodes=15, min_samples_leaf=16,
                                         l2_regularization=2., random_state=0).fit(x, y)


def spectral_frames(y, width):
    half = width // 2
    window = np.sin(np.pi * (np.arange(width) + .5) / width)
    framed = sliding_window_view(np.pad(y, (half, half), mode='reflect'), width)[::half]
    return np.fft.fft(framed * window, norm='ortho'), window


def packet_features(y, width):
    p = max(float(power(y)), EPS)
    coeff, _ = spectral_frames(y, width)
    psd = np.abs(coeff)**2
    ordered = np.fft.fftshift(psd, axes=-1)
    bands = ordered.reshape(len(psd), 16, -1).mean(-1) / p
    amplitude = np.abs(y)**2 / p
    lag = np.asarray([np.vdot(y[:-t], y[t:]) / ((len(y) - t) * p) for t in (1, 2, 4, 8)])
    stats = np.r_[np.log(np.maximum(np.quantile(bands, [.2, .5, .8], axis=0).ravel(), EPS)),
                  np.quantile(amplitude, [.1, .5, .9, .99]), lag.real, lag.imag,
                  np.abs(np.mean(y**2)) / p]
    offband = 2 * np.median(np.concatenate((ordered[:, :width//8], ordered[:, -width//8:]), axis=1)) / np.log(2.)
    return stats, float(offband), p


def spectral_direction(y, variance, width):
    coeff, window = spectral_frames(y, width)
    psd = uniform_filter1d(np.abs(coeff)**2, size=5, axis=-1, mode='wrap')
    psd = .7 * psd + .3 * psd.mean(0, keepdims=True)
    gain = np.clip(.5 * variance / np.maximum(psd, EPS), 0., 1.)
    frames = np.fft.ifft(-gain * coeff, norm='ortho') * window
    hop = width // 2
    padded = np.zeros(len(y) + width, dtype=np.complex128)
    for index, frame in enumerate(frames):
        padded[index * hop:index * hop + width] += frame
    return padded[hop:hop + len(y)].astype(np.complex64)


def design_matrix(x):
    return sliding_window_view(np.pad(x, TAP_RADIUS, mode='reflect'), 2 * TAP_RADIUS + 1)


def fit_action_target(clean, noiseless):
    columns = design_matrix(clean)[TAP_RADIUS:-TAP_RADIUS]
    cov = columns.conj().T @ columns
    penalty = .08 * np.trace(cov).real / cov.shape[0]
    prior = np.zeros(cov.shape[0], dtype=np.complex128)
    prior[TAP_RADIUS] = 1.
    fit = np.linalg.solve(cov + penalty * np.eye(len(cov)),
                          columns.conj().T @ noiseless[TAP_RADIUS:-TAP_RADIUS] + penalty * prior)
    return np.r_[fit.real, fit.imag]


def pack_action(coef):
    real, imag = np.split(coef, 2, axis=-1)
    return (real + 1j * imag).astype(np.complex64)


def fit_action_model(features, targets):
    return make_pipeline(StandardScaler(), Ridge(alpha=40.)).fit(features, targets)
