"""Replay small shape differences from source recordings with the factual operator."""

import numpy as np

from .w24_factor_audit import affine_phase, trace_components
from .w24_observation_residual import CHIRP_POINTS, nominal_chirp
from .w24_r31_direction_dose_fit import NAMESPACE
from .w24_r31_signal_response import RELATIVE_RMS


RECORDED_ARMS = {
    'native_recorded_augmentation': (),
    'native_recorded_response': ((0, 2),),
    'native_recorded_crossed': ((0, 2), (1, 3)),
}
RECORDED_VIEWS = 4
RECORDED_PAIRS = ((0, 2), (1, 3))
_CHIRP = np.asarray(nominal_chirp().tolist(), dtype=np.complex64)
_DETAIL_BINS = np.abs(np.fft.fftfreq(CHIRP_POINTS) * CHIRP_POINTS) <= 48


def donor_rows(rows, receivers, seed):
    """Choose one distinct row from the same receiver inside this partition."""
    rng = np.random.default_rng(seed)
    assignments = np.empty_like(rows)
    for receiver in np.unique(receivers[rows]):
        order = rng.permutation(np.flatnonzero(receivers[rows] == receiver))
        if len(order) < 2:
            raise ValueError('Recorded signal variation needs two packets per source receiver')
        assignments[order] = rows[np.roll(order, 1)]
    return assignments


def recorded_change(reference, donor):
    """Use aligned in-band recording detail with the reference gain removed."""
    carrier, _ = affine_phase(donor, reference)
    other = (donor * carrier.conj()).reshape(-1, CHIRP_POINTS)
    source = reference.reshape(other.shape)
    spectra = np.fft.fft(np.stack((source, other)) * _CHIRP.conj(), axis=-1)
    band, detail = np.fft.ifft(spectra * _DETAIL_BINS, axis=-1) * _CHIRP
    energy = np.square(np.abs(source), dtype=np.float64).sum(-1, keepdims=True)
    band_energy = np.square(np.abs(band)).sum(-1, keepdims=True)
    multiplier = (band.conj() * detail).sum(-1, keepdims=True) / np.maximum(band_energy, 1e-20)
    direction = detail - band * multiplier
    norm = np.linalg.norm(direction, axis=-1, keepdims=True)
    adjustment = RELATIVE_RMS * np.sqrt(energy) / np.maximum(norm, 1e-10)
    return (direction * adjustment).astype(np.complex64).ravel()


def recorded_views(scene, packet, *, donor):
    """Cross two noise realizations with the same measured signal variation."""
    physical, receiver, wave = packet
    if scene == 'clean':
        return (wave,) * 6
    delta = recorded_change(wave, donor)
    primary, reference, _, redraw, change = trace_components(
        wave, scene, receiver, physical, NAMESPACE, redraw=1, source_delta=delta)
    reference = reference.astype(np.complex64)
    return primary, reference, redraw, primary + change, reference + change, redraw + change
