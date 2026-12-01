"""Native received-waveform quality checks shared by both restoration grids."""

import torch

from experiments.pamf_lora_main.unified_inherited_fusion import rms
from experiments.pamf_lora_main.unified_native_engine import validate_native_iq
from experiments.pamf_restoration.models import complex_iq


RULES = ('high_coherence', 'low_coherence', 'even_power', 'central_spectrum',
         'typical_input', 'two_checks')
QUANTILES = (.10, .25, .50, .75, .90)


def descriptors(received):
    validate_native_iq(received)
    raw = complex_iq(received) if received.ndim == 3 else received
    normalized = raw / rms(raw)
    blocks = normalized.unflatten(-1, (8, -1))
    power = blocks.abs().square().mean(-1)
    concentration = power.amax(-1) / power.mean(-1).clamp_min(1.e-12)
    correlations = []
    for lag in (1, blocks.shape[-1] // 16):
        newer, older = blocks[..., lag:], blocks[..., :-lag]
        cross = (newer * older.conj()).mean(-1, keepdim=True).abs()
        correlations.append((cross / (rms(newer) * rms(older))).mean((1, 2)))
    coherence = .5 * (correlations[0] + correlations[1])
    spectrum = torch.fft.fft(normalized, norm='ortho').abs().square().clamp_min(1.e-6)
    flatness = spectrum.log().mean(-1).exp() / spectrum.mean(-1)
    return torch.stack((coherence, concentration, flatness), dim=1)


def quality_thresholds(source):
    return torch.quantile(source, source.new_tensor(QUANTILES), dim=0)


def correction_allowed(features, thresholds):
    high = features[:, 0] >= thresholds[2, 0]
    even = features[:, 1] <= thresholds[2, 1]
    spectrum = (features[:, 2] >= thresholds[1, 2]) & (features[:, 2] <= thresholds[3, 2])
    typical = ((features >= thresholds[0]) & (features <= thresholds[4])).all(1)
    twice = (high & even) | (high & spectrum) | (even & spectrum)
    return torch.stack((high, ~high, even, spectrum, typical, twice))
