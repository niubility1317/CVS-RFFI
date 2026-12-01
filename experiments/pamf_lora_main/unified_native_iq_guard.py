"""Native received-waveform quality checks shared by both restoration grids."""

import torch

from experiments.pamf_lora_main.unified_inherited_fusion import rms
from experiments.pamf_lora_main.unified_native_engine import validate_native_iq
from experiments.pamf_restoration.models import complex_iq, pair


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
    return torch.stack((coherence, concentration, spectral_flatness(normalized)), dim=1)


def spectral_flatness(normalized):
    spectrum = torch.fft.fft(normalized, norm='ortho').abs().square().clamp_min(1.e-6)
    return spectrum.log().mean(-1).exp() / spectrum.mean(-1)


def quality_thresholds(source):
    return torch.quantile(source, source.new_tensor(QUANTILES), dim=0)


def correction_allowed(features, thresholds):
    high = features[:, 0] >= thresholds[2, 0]
    even = features[:, 1] <= thresholds[2, 1]
    spectrum = (features[:, 2] >= thresholds[1, 2]) & (features[:, 2] <= thresholds[3, 2])
    typical = ((features >= thresholds[0]) & (features <= thresholds[4])).all(1)
    twice = (high & even) | (high & spectrum) | (even & spectrum)
    return torch.stack((high, ~high, even, spectrum, typical, twice))


class SpectrumGuard(torch.nn.Module):
    """Natively select the prior strong branch or its trained coarse correction."""

    def __init__(self, learned, bounds):
        super().__init__()
        limits = torch.as_tensor(bounds, dtype=torch.float32)
        if (limits.shape != (2,) or not bool(limits.isfinite().all())
                or not 0. <= float(limits[0]) <= float(limits[1]) <= 1.):
            raise ValueError('Expected the frozen Q25/Q75 spectrum limits')
        self.learned = learned
        self.register_buffer('limits', limits.clone())

    def enabled(self, received):
        validate_native_iq(received)
        raw = complex_iq(received) if received.ndim == 3 else received
        features = spectral_flatness(raw / rms(raw))
        if not bool(features.isfinite().all()):
            raise FloatingPointError('Invalid IQ spectrum')
        return (features >= self.limits[0]) & (features <= self.limits[1])

    def pair_outputs(self, received):
        paired = received.ndim == 3
        raw = complex_iq(received) if paired else received
        learned, _, valid, reference = self.learned.restore(raw, include_reference=True)
        return (pair(reference), pair(learned), valid) if paired else (reference, learned, valid)

    def reference_output(self, received):
        paired = received.ndim == 3
        raw = complex_iq(received) if paired else received
        base = self.learned.model
        if self.learned.anchor == 1:
            reference, _ = base.packet(raw, static_band=True)
            valid = torch.isfinite(reference).all()
        else:
            reference, _, valid = base.physical.solve(raw, reuse_innovation=True)
        if not bool(valid):
            raise FloatingPointError('Invalid frozen reference waveform')
        return pair(reference) if paired else reference

    def forward(self, received):
        active = self.enabled(received)
        result = torch.empty_like(received)
        if bool(active.any()):
            result[active] = self.learned(received[active])
        if bool((~active).any()):
            result[~active] = self.reference_output(received[~active])
        return result
