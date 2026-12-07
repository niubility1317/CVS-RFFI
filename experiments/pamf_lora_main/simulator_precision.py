"""Source diagnostic for real I/Q precision and the expected-noise discrepancy."""

from typing import NamedTuple

import numpy as np
from scipy.linalg import cholesky_banded, cho_solve_banded
from scipy.sparse import coo_matrix

from .simulator_inversion import RIDGE_FLOOR, complex_iq, real_receive_matrix, stacked_iq, symmetric_bands


PRECISION_ARMS = ("reference_inverse", "scalar_discrepancy", "full_precision", "full_discrepancy")
DISCREPANCY_BRACKET = (1. / 16., 16.)
DISCREPANCY_STEPS = 4


class PrecisionSolution(NamedTuple):
    wave: np.ndarray
    ridge: float
    residual: float
    outside: bool


def iq_noise_precision(main, image):
    """Precision of transformed proper complex noise, normalized to mean observation power."""
    plus, minus = main + image, main - image
    transform = np.stack((np.stack((plus.real, -minus.imag), axis=-1),
                          np.stack((plus.imag, minus.real), axis=-1)), axis=-2)
    covariance_shape = transform @ np.swapaxes(transform, -1, -2)
    scale = float(np.trace(covariance_shape, axis1=-2, axis2=-1).mean()) * .5
    if (not np.isfinite(covariance_shape).all() or not np.isfinite(scale) or scale <= 0.
            or np.linalg.eigvalsh(covariance_shape).min() <= scale * 1e-10):
        raise ValueError("Expected a nonsingular applied receiver noise transform")
    return scale * np.linalg.inv(covariance_shape)


def block_precision_matrix(blocks):
    indices = 2 * np.arange(len(blocks))
    rows = np.stack((indices, indices), axis=-1)[..., None] + np.array([0, 1])[None, :, None]
    cols = np.stack((indices, indices + 1), axis=-1)[:, None, :]
    rows = np.broadcast_to(rows, blocks.shape)
    cols = np.broadcast_to(cols, blocks.shape)
    return coo_matrix((blocks.ravel(), (rows.ravel(), cols.ravel())), shape=(2*len(blocks), 2*len(blocks))).tocsr()


def weighted_inverse(operator, observation, precision, initial_ridge, noise_power):
    weighted = observation if precision is None else precision @ observation
    adjoint = operator.T
    rhs = adjoint @ weighted
    banded = symmetric_bands(adjoint @ (operator if precision is None else precision @ operator))
    length = len(observation) // 2

    def solve(ridge):
        shifted = banded.copy()
        shifted[0] += ridge
        factor = cholesky_banded(shifted, lower=True, overwrite_ab=True, check_finite=False)
        estimate = cho_solve_banded((factor, True), rhs, check_finite=False)
        error = observation - operator @ estimate
        relative = float(error @ (error if precision is None else precision @ error) / length)
        return PrecisionSolution(complex_iq(estimate).astype(np.complex64), ridge, relative, False)

    reference = solve(initial_ridge)
    if noise_power == 0.:
        return reference, reference
    lower, upper = (solve(initial_ridge * ratio) for ratio in DISCREPANCY_BRACKET)
    if noise_power <= lower.residual:
        return reference, lower._replace(outside=True)
    if noise_power >= upper.residual:
        return reference, upper._replace(outside=True)
    if reference.residual >= noise_power:
        upper = reference
    else:
        lower = reference
    for _ in range(DISCREPANCY_STEPS):
        middle = solve(np.sqrt(lower.ridge * upper.ridge))
        if middle.residual >= noise_power:
            upper = middle
        else:
            lower = middle
    chosen = min((lower, upper), key=lambda result: abs(result.residual - noise_power))
    return reference, chosen


def simulator_precision_readouts(action, received, noise_power):
    """Preserve the observation and exact operator across both precision/regularization factors."""
    received = np.asarray(received, dtype=np.complex128)
    if received.ndim != 1 or not received.size or not np.isfinite(received).all():
        raise ValueError("Expected one finite native received waveform")
    if not np.isfinite(noise_power) or noise_power < 0.:
        raise ValueError("Expected one finite nonnegative nominal noise power")
    operator = real_receive_matrix(action)
    if operator.shape != (2 * received.size, 2 * received.size):
        raise ValueError("Simulator precision must preserve observed and source native lengths")
    observation = stacked_iq(received)
    raw_power = max(float(np.mean(np.abs(received) ** 2)), 1e-12)
    ridge = RIDGE_FLOOR + noise_power / raw_power
    scalar, adaptive_scalar = weighted_inverse(operator, observation, None, ridge, noise_power)
    if noise_power == 0.:
        full, adaptive_full = scalar, adaptive_scalar
        anisotropy = 1.
    else:
        blocks = iq_noise_precision(action.main, action.image)
        values = np.linalg.eigvalsh(blocks)
        anisotropy = float(np.median(values[:, 1] / values[:, 0]))
        full, adaptive_full = weighted_inverse(operator, observation, block_precision_matrix(blocks), ridge, noise_power)
    solutions = dict(zip(PRECISION_ARMS, (scalar, adaptive_scalar, full, adaptive_full), strict=True))
    return solutions, anisotropy
