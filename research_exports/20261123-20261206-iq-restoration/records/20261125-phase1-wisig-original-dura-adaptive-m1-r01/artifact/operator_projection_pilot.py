"""Source-only pilot. Freeze a structured operator from paired IQ before scoring."""

import multiprocessing as mp
from pathlib import Path
import sys

import numpy as np


ROOT = Path('2510044040/CV-SincNet').resolve()
RUN = '20261125-phase1-wisig-original-dura-adaptive-m1-r01'
sys.path.insert(0, str(ROOT / 'releases' / (RUN + '-release')))
from experiments.pamf_unrolled_restore import wisig_ten_channel_estimator as est
from experiments.pamf_unrolled_restore.wisig_paired_estimator import voltages


def selected(clean, obs):
    """Use the original candidate search, retaining the probes' input coordinates."""
    n = len(clean)
    dictionary = clean[est.OFFSETS]
    d_times = est.T[:, None, None] - est.LAGS[:, None] + est.DERIVATIVE_OFFSETS
    derivative = clean[est.reflect(d_times)] @ est.DERIVATIVE
    empty = np.empty((n, 0), complex)
    neutral = est.whitener(est.T, 0.)
    designs = est.compact(dictionary, obs, est.T)
    base = [np.all(dictionary[:, :, None] == a[:, None, :], axis=0).argmax(axis=0) for a in designs]
    starting = [est.fit_candidate(a, empty, obs, neutral, 1.) for a in designs]
    index = min(range(len(base)), key=lambda i: starting[i].weighted_error * (1 + 2 * starting[i].penalty / n))
    initial = starting[index]
    seed = est.initial_phase(initial.prediction, obs, est.T)
    seed_first = np.array([seed[0], 0.])
    coarse = est.polish(initial.design, seed_first, empty, obs, neutral, 1, 1.)
    residual = obs - min((initial, coarse), key=lambda x: x.weighted_error).prediction
    nuisance = est.randomized_tones(residual, est.T)
    if nuisance.shape[1]:
        coef, _, _ = est.least_squares(nuisance, residual)
        residual -= nuisance @ coef
    whiten = est.whitener(est.T, est.ar_correlation(residual, est.T))
    candidates = []

    def consider(design, ids, kinds, search, phase=None, dim=None):
        fit = (est.fit_candidate(design, nuisance, obs, whiten, search) if phase is None else
               est.polish(design, phase, nuisance, obs, whiten, dim, search))
        candidates.append((fit, design, tuple(ids), tuple(kinds)))

    for design, ids in zip(designs, base):
        consider(design, ids, ('constant',) * len(ids), 1.)
    consider(initial.design, base[index], ('constant',) * len(base[index]), 1., seed_first, 1)
    expansion = np.column_stack((dictionary, dictionary.conj()))
    derivatives = np.column_stack((derivative, derivative.conj()))
    for bank, phase, counts in ((dictionary, None, (2, 4, 7)), (expansion, seed, (2, 4, 7, 10))):
        matrix = whiten(bank if phase is None else bank * np.exp(1j * (est.PHASE @ seed))[:, None])
        y = whiten(obs)
        if nuisance.shape[1]:
            q, _ = np.linalg.qr(whiten(nuisance))
            matrix = matrix - q @ (q.conj().T @ matrix)
            y = y - q @ (q.conj().T @ y)
        for ids in est.pursuit(matrix, y, counts):
            design = bank[:, ids]
            count = len(ids)
            weight = .7 * count
            static = ('constant',) * count
            if phase is None:
                consider(design, ids, static, weight)
                continue
            consider(design, ids, static, weight, seed_first, 1)
            consider(design, ids, static, weight, phase, 2)
            if count in (4, 7):
                consider(np.column_stack((design, design * est.U[:, None])), np.tile(ids, 2),
                         static + ('linear',) * count, weight, phase, 2)
                rate = derivatives[:, ids]
                consider(np.column_stack((design, rate, rate * est.U[:, None])), np.tile(ids, 3),
                         static + ('derivative',) * count + ('linear_derivative',) * count, weight, phase, 2)
    fit, design, ids, kinds = min(candidates, key=lambda row: row[0].weighted_error * (1 + 4 * row[0].penalty / (n - row[0].dof)))
    power = np.sum(abs(design)**2, axis=1)
    nonzero = power > 1e-24
    rotation = np.sum(fit.design * design.conj(), axis=1)[nonzero] / power[nonzero]
    rotation = np.exp(1j * np.interp(est.T, est.T[nonzero], np.unwrap(np.angle(rotation))))
    lags = np.arange(-57, 64)
    direct = np.zeros((n, len(lags)), complex)
    image = np.zeros_like(direct)
    for index, kind, coef in zip(ids, kinds, fit.coefficient):
        bank = image if index >= len(est.LAGS) else direct
        lag = est.LAGS[index % len(est.LAGS)]
        gain = rotation * coef
        if 'linear' in kind:
            gain = gain * est.U
        if 'derivative' in kind:
            offsets = lag - est.DERIVATIVE_OFFSETS - lags[0]
            bank[:, offsets] += gain[:, None] * est.DERIVATIVE
        else:
            bank[:, lag - lags[0]] += gain
    indices = est.reflect(est.T[:, None] - lags)
    actual = clean[indices]
    reconstructed = np.sum(direct * actual + image * actual.conj(), axis=1)
    np.testing.assert_allclose(reconstructed, fit.prediction, atol=2e-7 * max(abs(obs).max(), 1.), rtol=1e-6)
    return direct[:, 57:], image[:, 57:]


def estimate(i):
    clean, received = voltages(CLEAN[i]), voltages(OBSERVED[i])
    direct, image = selected(clean, received)
    values = np.concatenate((direct, image.conj()))
    active = np.flatnonzero(np.any(values != 0, axis=0))
    kernel = np.zeros(64, complex)
    if not len(active):
        return kernel, np.zeros(256, complex), np.zeros(256, complex)
    matrix = values[:, active]
    _, vectors = np.linalg.eigh(matrix.conj().T @ matrix)
    axis = vectors[:, -1]
    kernel[active] = axis.conj()
    gains = matrix @ axis
    return kernel, gains[:256], gains[256:].conj()


def load(path):
    return np.load(path, allow_pickle=False, mmap_mode='r')


def cached(folder, ids):
    k = load(folder / 'kernel.npy')[ids].astype(float)
    c = load(folder / 'coefficients.npy')[ids].astype(float)
    return k[:, 0] + 1j*k[:, 1], c[:, 0] + 1j*c[:, 1], c[:, 2] + 1j*c[:, 3]


def apply(parts, x):
    k, a, b = parts
    reflection = np.r_[np.arange(63, 0, -1), np.arange(256)]
    filtered = np.fft.ifft(np.fft.fft(x[..., reflection], n=512) * np.fft.fft(k, n=512))[..., 63:319]
    return a*filtered + b*filtered.conj()


def error(x, y):
    return np.mean(abs(x-y)**2, axis=-1) / np.maximum(np.mean(abs(y)**2, axis=-1), 1e-4)


if __name__ == '__main__':
    number = int(sys.argv[1]) if len(sys.argv) > 1 else 11
    cohort = ROOT / 'runs' / RUN / 'estimates' / f'{number:02d}'
    assert (cohort / 'complete.json').is_file()
    source = ROOT / 'runs/20261019-phase1-restoration-learned-action-source-s2026092701-r07/cache'
    epoch = source / 'epochs' / f'{number:02d}'
    initial_ids = np.random.default_rng(632118).choice(63000, 1536, replace=False)
    all_ids = np.sort(initial_ids if number == 11 else np.random.default_rng(137149).choice(
        np.setdiff1d(np.arange(63000), initial_ids), 3072, replace=False))
    raw = load(source / 'train/clean.npy')[all_ids]
    rx = load(epoch / 'received.npy')[all_ids]
    distorted = np.any(raw != rx, axis=(1, 2))
    CLEAN, OBSERVED = raw[distorted], rx[distorted]
    indices = all_ids[distorted]
    with mp.get_context('fork').Pool(8) as pool:
        fitted = tuple(np.stack(v) for v in zip(*pool.map(estimate, range(len(indices)), chunksize=16)))
    assert all(np.isfinite(v).all() for v in fitted)
    # Start comparison only after every candidate operator above is computed.
    previous, reference = cached(cohort, indices), cached(epoch, indices)
    with np.load(epoch / 'groups.npz', allow_pickle=False) as handle:
        scenes = handle['scene'][indices]
    rng = np.random.default_rng(632108 + number)
    z = (rng.normal(size=(2, len(indices), 256)) + 1j*rng.normal(size=(2, len(indices), 256))) / np.sqrt(2.)
    truth = apply(reference, z)
    score = [error(apply(parts, z), truth).mean(axis=0) for parts in (previous, fitted)]
    x = voltages(CLEAN)
    truth = apply(reference, x)
    score += [error(apply(parts, x), truth) for parts in (previous, fitted)]
    print('epoch', number, 'selected', len(all_ids), 'zero_operator', int(np.sum(np.max(abs(fitted[0]), axis=1) == 0.)), flush=True)
    for scene in ('all', *sorted(set(scenes))):
        select = np.ones(len(indices), dtype=bool) if scene == 'all' else scenes == scene
        values = np.asarray(score)[:, select]
        print(scene, int(select.sum()), 'means', values.mean(axis=1).tolist(),
              'p90', np.quantile(values, .90, axis=1).tolist(), flush=True)
