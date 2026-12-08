"""Band-specific complex recovery in parallel with native temporal refinement."""

import math

import torch
from torch import nn

from .w24_observation_residual import CHIRP_POINTS, offband_power
from .w24_r31_native_transfer import NativeTransfer
from .w24_r31_noise_cross import NEAR_BINS


DUAL_BAND_ARM = 'native_noise_cross_dual_band'


class BandCorrection(nn.Module):
    def __init__(self):
        super().__init__()
        self.field = nn.Sequential(nn.Conv1d(9, 24, 5, padding=2), nn.SiLU(),
                                   nn.Conv1d(24, 24, 5, dilation=3, padding=6), nn.SiLU())
        self.output = nn.Conv1d(24, 4, 1)
        nn.init.normal_(self.output.weight, std=.003)
        nn.init.zeros_(self.output.bias)

    def forward(self, evidence, mask):
        evidence = evidence * mask
        magnitude = evidence.abs().log1p()
        cues = torch.cat((evidence.real.asinh(), evidence.imag.asinh(), magnitude), dim=2)
        field = self.output(self.field(cues.flatten(0, 1))).tanh().unflatten(0, cues.shape[:2])
        gain_real, gain_imag, direct_real, direct_imag = field.unbind(2)
        gain = torch.complex(gain_real, gain_imag)
        direct = torch.complex(direct_real, direct_imag)
        return (gain * evidence[:, :, 0] + direct) * mask


class DualBandTransfer(NativeTransfer):
    def __init__(self):
        super().__init__(with_peer=False, free_residual=True)
        self.near = BandCorrection()
        self.far = BandCorrection()
        bins = torch.arange(-CHIRP_POINTS // 2, CHIRP_POINTS // 2)
        self.register_buffer('near_mask', bins.abs() <= NEAR_BINS, persistent=False)

    def spectral_edits(self, observed, anchor, base):
        def spectrum(wave):
            chirps = wave.unflatten(-1, (-1, CHIRP_POINTS)) * self.chirp.conj()
            return torch.fft.fftshift(torch.fft.fft(chirps, norm='ortho'), dim=-1)

        baseline = spectrum(base)
        dominant = baseline.gather(-1, baseline.abs().argmax(dim=-1, keepdim=True))
        amplitude = dominant.abs()
        axis = torch.where(amplitude > 1e-6, dominant / amplitude.clamp_min(1e-6), 1.)
        sigma = (offband_power(observed) / math.log(2.)).clamp_min(1e-5).sqrt()[:, None, None]
        evidence = torch.stack((spectrum(observed - base), spectrum(anchor - base), baseline), dim=2)
        evidence = evidence * (axis.conj() / sigma).unsqueeze(2)

        def wave(edit):
            chirps = torch.fft.ifft(torch.fft.ifftshift(edit * axis * sigma, dim=-1), norm='ortho')
            return (chirps * self.chirp).flatten(-2)

        return wave(self.near(evidence, self.near_mask)), wave(self.far(evidence, ~self.near_mask))

    def proposal(self, observed, anchor, base):
        near, far = self.spectral_edits(observed, anchor, base)
        return super().proposal(observed, anchor, base) + near + far
