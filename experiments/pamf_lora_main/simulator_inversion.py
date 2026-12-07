"""Signed observation-band correction through a fixed simulator-assisted inverse."""

from typing import NamedTuple

import numpy as np
from scipy.linalg import cholesky_banded, cho_solve_banded
from scipy.sparse import coo_matrix
import torch
from torch import nn

from .observation_gain import zero_head


BANDS = 4
RIDGE_FLOOR = .05
GAIN_LIMIT = .75
FEATURES = 5


class InverseEvidence(NamedTuple):
    front: np.ndarray
    delivered: np.ndarray
    features: np.ndarray


def expected_noise_power(metadata, trace, aperture):
    """Output noise power in the observed IQ units after the applied receiver response."""
    variance = metadata["added_noise_variance_reference"] * 10. ** (metadata["agc_gain_db"] / 10.)
    main, image = trace["operator_main"][aperture], trace["operator_image"][aperture]
    return float(variance * (np.abs(main) ** 2 + np.abs(image) ** 2).mean())


def real_receive_matrix(action):
    """Use interleaved real I/Q indices to retain the physical operator bandwidth."""
    taps = action.propagation.tocoo()
    direct = action.main[taps.row] * taps.data
    image = action.image[taps.row] * taps.data.conj()
    plus, minus = direct + image, direct - image
    rows = 2 * taps.row
    cols = 2 * taps.col
    matrix = coo_matrix((np.concatenate((plus.real, -minus.imag, plus.imag, minus.real)),
                         (np.concatenate((rows, rows, rows + 1, rows + 1)),
                          np.concatenate((cols, cols + 1, cols, cols + 1)))),
                        shape=tuple(2 * size for size in taps.shape)).tocsr()
    matrix.eliminate_zeros()
    return matrix


def stacked_iq(wave):
    return np.stack((wave.real, wave.imag), axis=-1).reshape(*wave.shape[:-1], -1)


def complex_iq(stacked):
    return stacked[..., ::2] + 1j * stacked[..., 1::2]


def band_masks(length):
    axis = np.fft.fftfreq(length)
    indices = ((axis + .5) * BANDS).astype(np.intp)
    return indices == np.arange(BANDS)[:, None]


def symmetric_bands(matrix):
    normal = matrix.tocoo()
    lower = normal.row >= normal.col
    offset = normal.row[lower] - normal.col[lower]
    banded = np.zeros((int(offset.max(initial=0)) + 1, normal.shape[0]))
    banded[offset, normal.col[lower]] = normal.data[lower]
    return banded


def inverse_system(action):
    """Build the receiver normal matrix once for repeated noisy views."""
    operator = real_receive_matrix(action)
    return operator, symmetric_bands(operator.T @ operator)


def inverse_evidence(action, received, noise_power, *, system=None):
    """Compute the inverse and deliveries of each observation residual band using one factorization."""
    received = np.asarray(received, dtype=np.complex128)
    if received.ndim != 1 or received.size < BANDS or not np.isfinite(received).all():
        raise ValueError("Expected one finite native received packet")
    if not np.isfinite(noise_power) or noise_power < 0.:
        raise ValueError("Expected nonnegative finite metadata noise power")
    operator, normal = inverse_system(action) if system is None else system
    if operator.shape != (2 * received.size, 2 * received.size):
        raise ValueError("Simulator operator must preserve the native packet length")
    banded = normal.copy()
    energy = max(float(np.mean(np.abs(received) ** 2)), 1e-12)
    ridge = RIDGE_FLOOR + noise_power / energy
    banded[0] += ridge
    factor = cholesky_banded(banded, lower=True, overwrite_ab=True, check_finite=False)

    def solve(obs):
        rhs = operator.T @ stacked_iq(obs).T
        return complex_iq(cho_solve_banded((factor, True), rhs, check_finite=False).T)

    front = solve(received)
    residual = received - action(front)
    masks = band_masks(received.size)
    partition = np.fft.ifft(np.fft.fft(residual, norm="ortho")[None, :] * masks, axis=-1, norm="ortho")
    delivered = solve(partition)
    prior_bands = np.fft.fft(front, norm="ortho")[None, :] * masks
    received_bands = np.fft.fft(received, norm="ortho")[None, :] * masks
    def mean_power(wave):
        return np.mean(np.abs(wave) ** 2, axis=-1)

    delivered_energy = mean_power(delivered)
    alignment = np.mean((np.conj(front)[None, :] * delivered).real, axis=-1)
    alignment /= np.sqrt(float(mean_power(front)) * delivered_energy + 1e-24)
    features = np.stack((np.log1p(mean_power(partition) / energy), np.log1p(mean_power(prior_bands) / energy),
                         np.log1p(mean_power(received_bands) / energy), alignment,
                         np.full(BANDS, np.log1p(noise_power / energy))))
    if not (np.isfinite(front).all() and np.isfinite(delivered).all() and np.isfinite(features).all()):
        raise FloatingPointError("Nonfinite simulator inversion evidence")
    return InverseEvidence(front.astype(np.complex64), delivered.astype(np.complex64), features.astype(np.float32))


class InverseGain(nn.Module):
    """Real coefficients on the observed residual bands before the same linear inverse."""

    def __init__(self, mode):
        super().__init__()
        if mode not in ("fixed", "conditional"):
            raise ValueError("Unknown inverse gain mode")
        self.mode = mode
        if mode == "conditional":
            self.net = nn.Sequential(nn.Conv1d(FEATURES, 24, 3, padding=1, padding_mode="circular"), nn.SiLU(),
                                     nn.Conv1d(24, 24, 3, padding=1, padding_mode="circular"), nn.SiLU(),
                                     zero_head(nn.Conv1d(24, 1, 1)))
        else:
            self.logits = nn.Parameter(torch.zeros(BANDS))

    def coefficients(self, features):
        logits = self.net(features).squeeze(1) if self.mode == "conditional" else self.logits.expand(len(features), -1)
        return GAIN_LIMIT * logits.tanh()

    def forward(self, front, delivered, features):
        gain = self.coefficients(features)
        return front + (gain.unsqueeze(-1) * delivered).sum(dim=-2)
