"""Carrier-aligned multiscale complex restoration in a native IQ basis."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .w24_observation_residual import CHIRP_POINTS, offband_power
from .w24_r31_native_transfer import NativeTransfer, realize_edit, smooth


WAVELET_RELIABILITY_ARM = 'native_wavelet_reliability'
WAVELET_ARMS = {'native_wavelet_shape': False, 'native_wavelet_detail': True, WAVELET_RELIABILITY_ARM: True}
WAVELET_LEVELS = 5
WAVELET_WEIGHT = .35
WAVELET_METRICS = tuple(f'{family}_detail_{level}' for family in ('parent', 'restored', 'feasible')
                        for level in range(1, WAVELET_LEVELS + 1))
INV_ROOT_TWO = 2. ** -.5


def haar_analysis(wave):
    """Return one complex coarse tensor and five detail tensors, finest first."""
    details = []
    for _ in range(WAVELET_LEVELS):
        even, odd = wave[..., ::2], wave[..., 1::2]
        wave = (even + odd) * INV_ROOT_TWO
        details.append((even - odd) * INV_ROOT_TWO)
    return wave, tuple(details)


def haar_synthesis(coarse, details):
    """Invert the orthonormal transform in the original sampling order."""
    wave = coarse
    for detail in reversed(details):
        even, odd = (wave + detail) * INV_ROOT_TWO, (wave - detail) * INV_ROOT_TWO
        wave = torch.stack((even, odd), dim=-1).flatten(-2)
    return wave


def scale_detail_errors(waveform, reference, frame, sigma):
    """Normalize each detail error by true signal detail power and a noise floor."""
    def bands(wave):
        aligned = wave.unflatten(-1, (-1, CHIRP_POINTS)) * frame.conj()
        return haar_analysis(aligned)[1]

    truth = bands(reference)
    differences = bands(waveform - reference)
    floor = .25 * sigma.square().flatten(1).squeeze(-1)
    pairs = zip(differences, truth, strict=True)
    return torch.stack(tuple(error.abs().square().mean(dim=(-2, -1))
                             / target.abs().square().mean(dim=(-2, -1)).maximum(floor)
                             for error, target in pairs), dim=-1)


def wavelet_loss(waveform, reference, frame, sigma, active):
    detail_error = scale_detail_errors(waveform, reference, frame, sigma).log1p().mean(-1)
    return (detail_error * active).sum() / active.sum().clamp_min(1)


def reliability_band_errors(waveform, reference, frame, sigma):
    """Give reproducible signal detail more weight while retaining all six bands."""
    def powers(wave):
        aligned = wave.unflatten(-1, (-1, CHIRP_POINTS)) * frame.conj()
        coarse, detail = haar_analysis(aligned)
        coarse = coarse - coarse.mean(-1, keepdim=True)
        return torch.stack(tuple(band.abs().square().mean(dim=(-2, -1)) for band in (*detail, coarse)), dim=-1)

    clean_power = powers(reference)
    noise = sigma.square().flatten(1)
    confidence = clean_power / (clean_power + noise)
    weights = confidence / confidence.sum(-1, keepdim=True).clamp_min(1e-8)
    error = powers(waveform - reference) / clean_power.maximum(.25 * noise)
    return error, weights


def reliability_wavelet_loss(waveform, reference, frame, sigma, active):
    error, weights = reliability_band_errors(waveform, reference, frame, sigma)
    detail_error = (error.log1p() * weights).sum(-1)
    return (detail_error * active).sum() / active.sum().clamp_min(1)


def carrier_frame(observed, base, chirp):
    baseline = base.unflatten(-1, (-1, CHIRP_POINTS)) * chirp.conj()
    carrier = smooth(baseline, 33)
    magnitude = carrier.abs()
    axis = torch.where(magnitude > 1e-7, carrier / magnitude.clamp_min(1e-7), 1.)
    sigma = (offband_power(observed) / math.log(2.)).clamp_min(1e-5).sqrt()[:, None, None]
    return axis * chirp, sigma


class SubbandField(nn.Module):
    def __init__(self, channels, width=24):
        super().__init__()
        self.input = nn.Conv1d(channels, width, 5, padding=2)
        self.context = nn.Conv1d(width, width, 3, dilation=2, padding=2)
        self.output = nn.Conv1d(width, 2, 1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, features):
        hidden = F.silu(self.input(features))
        hidden = hidden + .5 * F.silu(self.context(hidden))
        edit = torch.complex(*self.output(hidden).tanh().unbind(1))
        return hidden, edit


class PacketWaveletField(nn.Module):
    def __init__(self):
        super().__init__()
        self.coarse = SubbandField(16)
        self.details = nn.ModuleList(SubbandField(32) for _ in range(WAVELET_LEVELS))

    @staticmethod
    def quadratures(coefficients):
        return torch.cat((coefficients.real.asinh(), coefficients.imag.asinh()), dim=2).flatten(0, 1)

    def forward(self, evidence):
        coarse, levels = haar_analysis(evidence)
        # Share only a robust coarse summary. Fine scales use their own chirp.
        peer = torch.complex(coarse.real.median(1, keepdim=True).values, coarse.imag.median(1, keepdim=True).values)
        features = self.quadratures(torch.cat((coarse, peer.expand_as(coarse)), dim=2))
        hidden, coarse_edit = self.coarse(features)
        edits = []
        for decoder, detail in zip(self.details, reversed(levels), strict=True):
            context = F.interpolate(hidden, size=detail.shape[-1], mode='linear', align_corners=False)
            hidden, edit = decoder(torch.cat((self.quadratures(detail), context), dim=1))
            edits.append(edit)
        return haar_synthesis(coarse_edit, tuple(reversed(edits))).unflatten(0, evidence.shape[:2])


class NativeWaveletTransfer(NativeTransfer):
    def __init__(self):
        super().__init__(with_peer=False, free_residual=True)
        self.wavelet = PacketWaveletField()

    def readout_frame(self, observed, base):
        return carrier_frame(observed, base, self.chirp)

    def forward(self, observed, anchor, base, old, radius, active):
        proposal = self.proposal(observed, anchor, base)
        frame, sigma = self.readout_frame(observed, base)
        raw = torch.stack((observed - base, anchor - base, base, proposal), dim=1)
        coefficients = (raw.unflatten(-1, (-1, CHIRP_POINTS)).transpose(1, 2)
                        * (frame.conj() / sigma).unsqueeze(2))
        detail = (self.wavelet(coefficients) * frame * sigma).flatten(-2)
        return realize_edit(proposal + detail, base, old, radius, active)
