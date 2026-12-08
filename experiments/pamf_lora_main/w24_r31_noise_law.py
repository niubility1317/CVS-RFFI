"""Calibrate native IQ noise statistics, then use them in the residual path."""

import numpy as np
import torch
from torch import nn

from .w24_multiscale_phase import PhaseField
from .w24_observation_residual import CHIRP_POINTS, NATIVE_FS, OFFBAND_START
from .w24_r31_native_transfer import NativeTransfer, realize_edit, smooth
from .w24_r31_scale_training import noise_offset_db


NOISE_LAW_ARMS = {'native_noise_law_scalar': 'scalar', 'native_noise_law_improper': 'improper'}
NOISE_LAW_WEIGHT = .35
NOISE_LAW_METRICS = ('observed_power_log_mse', 'calibrated_power_log_mse',
                     'observed_pseudo_covariance_mse', 'calibrated_pseudo_covariance_mse', 'true_impropriety')
BLOCK = 128
TILES = CHIRP_POINTS // BLOCK


def simulator_noise_law(main, image, variance):
    """Return block averages of E|n|² and E[n²] for n = main*w + image*conj(w)."""
    power = variance * (np.abs(main)**2 + np.abs(image)**2)
    pseudo_covariance = 2. * variance * main * image
    values = tuple(x.reshape(-1, TILES, BLOCK).mean(-1) for x in (power, pseudo_covariance.real, pseudo_covariance.imag))
    return np.stack(values, axis=-1).astype(np.float32)


def noise_law_views(scene, packet):
    if scene == 'clean':
        missing = np.zeros((len(packet[2]) // CHIRP_POINTS, TILES, 3), dtype=np.float32)
        return (packet[2],) * 3 + (missing, missing)
    from .w24_factor_audit import trace_components
    from .w24_r31_direction_dose_fit import NAMESPACE

    physical, receiver, wave = packet
    raw, clean, _, redraw, law = trace_components(wave, scene, receiver, physical, NAMESPACE,
                                                   redraw=1, include_noise_law=True)
    clean = clean.astype(np.complex64)
    offset = noise_offset_db(scene, packet)
    if offset == 0:
        return raw, clean, redraw, law, law
    gain = np.float32(10. ** (offset / 20.))
    return raw, clean, clean + gain * (redraw - clean), law, law * gain**2


def iq_law_mapping(wave, power, coherence, *, inverse=False):
    """Apply the symmetric square root or inverse square root of real I/Q covariance."""
    magnitude = coherence.abs()
    axis = coherence / magnitude.clamp_min(1e-8)
    high = (.5 * power * (1. + magnitude)).clamp_min(1e-7).sqrt()
    low = (.5 * power * (1. - magnitude)).clamp_min(1e-7).sqrt()
    if not inverse:
        high, low = high.reciprocal(), low.reciprocal()
    direct = .5 * (high + low)
    image = .5 * (high - low) * axis
    tiles = wave.unflatten(-1, (-1, BLOCK))
    return (direct[..., None] * tiles + image[..., None] * tiles.conj()).flatten(-2)


def law_errors(prediction, truth):
    power, coherence = prediction
    true_power = truth[..., 0]
    true_coherence = torch.complex(truth[..., 1], truth[..., 2]) / true_power.clamp_min(1e-8)
    power_error = (power.clamp_min(1e-8).log() - true_power.clamp_min(1e-8).log()).square()
    coherence_error = (coherence - true_coherence).abs().square()
    return power_error, coherence_error, true_coherence.abs()


def noise_covariance_loss(prediction, truth, *, mode):
    power, coherence, _ = law_errors(prediction, truth)
    terms = power if mode == 'scalar' else power + (coherence / .01).log1p()
    valid = truth[..., 0] > 0.
    return (terms * valid).sum() / valid.sum().clamp_min(1)


class NoiseLawTransfer(NativeTransfer):
    """Condition a complex residual branch on a learned local noise covariance."""

    def __init__(self, mode):
        super().__init__(with_peer=False, free_residual=True)
        self.mode = mode
        mixed = mode == 'improper'
        self.covariance = nn.Sequential(nn.Conv2d(9, 24, 3, padding=1), nn.SiLU(),
                                        nn.Conv2d(24, 24, 3, padding=1), nn.SiLU(), nn.Conv2d(24, 3 if mixed else 1, 1))
        nn.init.zeros_(self.covariance[-1].weight)
        nn.init.zeros_(self.covariance[-1].bias)
        self.correction = PhaseField(10 if mixed else 8, 2)

    def laws(self, observed, base):
        waves = torch.stack((observed, base), dim=1)
        frequencies = torch.fft.fftfreq(observed.shape[-1], d=1 / NATIVE_FS, device=observed.device)
        outer = frequencies.abs() >= OFFBAND_START
        filtered = torch.fft.ifft(torch.fft.fft(waves) * outer) * outer.float().mean().rsqrt()
        filtered = filtered.unflatten(-1, (-1, TILES, BLOCK))
        energy = filtered.abs().square().mean(-1).clamp_min(1e-6)
        pseudo = filtered.square().mean(-1) / energy
        primary, prior = energy.unbind(1)
        seen, shaped = pseudo.unbind(1)
        packet = primary.flatten(1).median(1).values[:, None, None]
        contrast = (primary / packet).log()
        signal = (base.unflatten(-1, (-1, TILES, BLOCK)).abs().square().mean(-1) / packet).log1p()
        site = torch.linspace(-1., 1., TILES, device=base.device).expand_as(primary)
        level = packet.log().expand_as(primary)
        fields = torch.stack((contrast, seen.real, seen.imag, (prior / packet).log1p(), shaped.real,
                              shaped.imag, signal, site, level), dim=1)
        estimate = self.covariance(fields)
        power = primary * (2. * estimate[:, 0].tanh()).exp()
        coherence = torch.zeros_like(seen)
        if self.mode == 'improper':
            coordinate = torch.complex(estimate[:, 1], estimate[:, 2])
            coherence = .95 * coordinate / (1. + coordinate.abs().square()).sqrt()
        return (power, coherence), (primary, seen)

    def details(self, observed, anchor, base, old, radius, active):
        proposed = self.proposal(observed, anchor, base)
        (power, coherence), measured = self.laws(observed, base)
        baseline = base.unflatten(-1, (-1, CHIRP_POINTS)) * self.chirp.conj()
        carrier = smooth(baseline, 9)
        phase = torch.where(carrier.abs() > 1e-7, carrier / carrier.abs().clamp_min(1e-7), 1.)
        frame = phase * self.chirp
        normalized = tuple(iq_law_mapping(wave.reshape_as(frame), power, coherence) * frame.conj()
                           for wave in (observed - base, anchor - base, proposed))
        level = power.sqrt().repeat_interleave(BLOCK, dim=-1)
        cues = [level.log(), (baseline.abs() / level).log1p()]
        if self.mode == 'improper':
            asymmetry = coherence.repeat_interleave(BLOCK, dim=-1) * frame.conj().square()
            cues.extend((asymmetry.real, asymmetry.imag))
        quadratures = tuple(component for wave in normalized for component in (wave.real.asinh(), wave.imag.asinh()))
        fields = torch.stack((*quadratures, *cues), dim=2).flatten(0, 1)
        gain = self.correction(fields).tanh().unflatten(0, frame.shape[:2])
        edit = torch.complex(*gain.unbind(2)) * frame
        restored_scale = iq_law_mapping(edit, power, coherence, inverse=True).flatten(-2)
        return realize_edit(proposed + restored_scale, base, old, radius, active), (power, coherence), measured

    def forward(self, *inputs):
        update, _, _ = self.details(*inputs)
        return update
