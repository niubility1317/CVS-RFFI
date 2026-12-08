"""Estimate preservation of controlled source IQ variations at fixed added noise."""

import numpy as np

from .w24_observation_residual import CHIRP_POINTS


SIGNAL_ARMS = {'native_signal_augmentation': 0., 'native_signal_response': .35}
SIGNAL_VIEWS = 3
SIGNAL_METRICS = ('parent_response_error', 'response_error', 'teacher_response_error', 'response_gain')
RELATIVE_RMS = .035
_FREQUENCIES = np.array([-11, -6, -3, -1, 1, 3, 6, 11])
_CARRIERS = np.exp(2j * np.pi * _FREQUENCIES[:, None] * np.arange(CHIRP_POINTS) / CHIRP_POINTS)


def signal_change(reference, seed):
    """Make a smooth private chirp variation with no common complex gain."""
    chirps = reference.reshape(-1, CHIRP_POINTS)
    rng = np.random.default_rng(seed)
    weights = rng.standard_normal((len(chirps), len(_FREQUENCIES), 2))
    envelope = (weights[..., 0] + 1j * weights[..., 1]) @ _CARRIERS
    power = np.square(np.abs(chirps))
    energy = power.sum(-1, keepdims=True, dtype=np.float64)
    gain = (power * envelope).sum(-1, keepdims=True)
    variation = chirps * (envelope - gain / np.maximum(energy, 1e-20))
    relative = np.sqrt(np.square(np.abs(variation)).sum(-1, keepdims=True) / np.maximum(energy, 1e-20))
    return (RELATIVE_RMS * variation / np.maximum(relative, 1e-10)).astype(np.complex64).ravel()


def signal_views(scene, packet, *, draw):
    """Keep both registered exposures and add one signal-only counterfactual."""
    if scene == 'clean':
        return (packet[2],) * 5
    from leo_practical.channel import stable_seed

    physical, receiver, _ = packet
    primary, reference, redraw = draw(scene, packet)
    seed = stable_seed(2026120874, scene, str(physical), receiver, 'signal-response')
    delta = signal_change(reference, seed)
    return primary, reference, redraw, primary + delta, reference + delta


def response_metrics(aperture, restored, reference, scale, *, views=SIGNAL_VIEWS, pair=(0, 2)):
    """Compare output and true IQ differences in the primary observation's units."""
    first, second = pair
    normalizers = scale.unflatten(0, (-1, views))
    ratio = normalizers[:, second] / normalizers[:, first]

    def contrast(wave):
        group = wave.unflatten(0, (-1, views))
        return aperture(group[:, second] * ratio - group[:, first]).flatten(1)

    expected = contrast(reference)
    actual = contrast(restored)
    energy = expected.abs().square().mean(-1).clamp_min(1e-6)
    error = (actual - expected).abs().square().mean(-1) / energy
    gain = (actual * expected.conj()).mean(-1).real / energy
    return error, gain
