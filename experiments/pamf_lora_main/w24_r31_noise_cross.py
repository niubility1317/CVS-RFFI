"""Cross two source noise realizations by band at fixed received signal."""

import numpy as np
import torch

from .w24_observation_residual import CHIRP_POINTS, nominal_chirp


NOISE_CROSS_ARMS = {
    'native_noise_cross_aug': 'augmentation',
    'native_noise_cross_full': 'full',
    'native_noise_cross_untouched': 'untouched',
    'native_noise_cross_dual_band': 'full',
}
NOISE_CROSS_VIEWS = 3
NOISE_CROSS_WEIGHT = .35
NOISE_CROSS_METRICS = ('full_far_change', 'full_near_change', 'untouched_near', 'untouched_far')
NEAR_BINS = 48
_CHIRP = np.asarray(nominal_chirp().tolist(), dtype=np.complex64)
_BINS = np.arange(CHIRP_POINTS)
_NEAR = np.minimum(_BINS, CHIRP_POINTS - _BINS) <= NEAR_BINS


def numpy_near(wave):
    chirps = wave.reshape(*wave.shape[:-1], -1, CHIRP_POINTS)
    spectrum = np.fft.fft(chirps * _CHIRP.conj(), axis=-1)
    projected = np.fft.ifft(spectrum * _NEAR, axis=-1) * _CHIRP
    return projected.reshape(wave.shape).astype(wave.dtype)


def native_near(wave, chirp):
    chirps = wave.unflatten(-1, (-1, CHIRP_POINTS))
    bins = torch.arange(CHIRP_POINTS, device=wave.device)
    near = torch.minimum(bins, CHIRP_POINTS - bins) <= NEAR_BINS
    spectrum = torch.fft.fft(chirps * chirp.conj(), dim=-1)
    return (torch.fft.ifft(spectrum * near, dim=-1) * chirp).flatten(-2)


def noise_cross_views(scene, packet, *, draw):
    if scene == 'clean':
        return (packet[2],) * 4
    primary, reference, redraw = draw(scene, packet)
    mixed = redraw + numpy_near(primary - redraw)
    return primary, reference, redraw, mixed


def response_errors(aperture, observed, residual, active, scale, chirp, *, untouched=False):
    """Measure contrast error against the feasible teacher in primary input units."""
    scales = scale.unflatten(0, (-1, NOISE_CROSS_VIEWS))
    ratio = scales / scales[:, :1]

    def contrast(wave):
        groups = wave.unflatten(0, (-1, NOISE_CROSS_VIEWS)) * ratio
        return groups[:, 2:] - groups[:, :2]

    response = contrast(residual)
    if untouched:
        near = native_near(response, chirp)
        response = torch.stack((near[:, 0], response[:, 1] - near[:, 1]), dim=1)
    energy = contrast(observed).abs().square().mean(-1).clamp_min(1e-4)
    error = aperture(response).abs().square().flatten(2).mean(-1) / energy
    mask = active.unflatten(0, (-1, NOISE_CROSS_VIEWS))
    return error, mask[:, 2:] & mask[:, :2]


def response_loss(aperture, observed, residual, active, scale, chirp, *, untouched):
    error, valid = response_errors(aperture, observed, residual, active, scale, chirp, untouched=untouched)
    return (torch.log1p(error) * valid).sum() / valid.sum().clamp_min(1)
