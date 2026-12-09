"""Two-stage full-packet complex restoration in an overlapping Fourier frame."""

from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from .w24_observation_residual import CHIRP_POINTS, nominal_chirp
from .w24_r31_joint import AxialPacketLayer, carrier_frame
from .w24_r31_local_direction import LocalDirectionTransfer
from .w24_r31_native_transfer import realize_edit


PACKET_SPECTRAL_ARMS = {'native_packet_spectral': False, 'native_packet_spectral_noise': True}
PACKET_SPECTRAL_OBJECTIVE = 'r155_native_packet_overlap_spectral_v1'
PACKET_SPECTRAL_METRICS = ('spectral_parent_w24_mse', 'spectral_stage1_w24_mse', 'spectral_increment_alignment',
                           'spectral_noise_relative_mse', 'spectral_prior_relative_mse')
WINDOW = 128
HOP = 32
PADDING = WINDOW // 2
PADDED = CHIRP_POINTS + 2 * PADDING
FRAMES = 1 + (PADDED - WINDOW) // HOP
BINS = 32
BANDS = WINDOW // BINS
CHIRPS = 8


class OverlapFrame(nn.Module):
    """Analysis and synthesis with zero padding at each chirp boundary."""

    def __init__(self):
        super().__init__()
        window = torch.hann_window(WINDOW).sqrt()
        overlap = self.overlap_add(window.square()[None, :, None].expand(1, WINDOW, FRAMES))[0, 0]
        self.register_buffer('window', window, persistent=False)
        self.register_buffer('overlap', overlap[PADDING:PADDING + CHIRP_POINTS], persistent=False)

    @staticmethod
    def overlap_add(frames):
        return F.fold(frames, (1, PADDED), (1, WINDOW), stride=(1, HOP)).squeeze(-2)

    def analysis(self, wave):
        patches = F.pad(wave, (PADDING, PADDING)).unfold(-1, WINDOW, HOP)
        return torch.fft.fftshift(torch.fft.fft(patches * self.window, norm='ortho'), dim=-1)

    def synthesis(self, coefficients):
        shifted = torch.fft.ifftshift(coefficients, dim=-1)
        patches = torch.fft.ifft(shifted, norm='ortho') * self.window
        quadratures = torch.view_as_real(patches.contiguous()).flatten(0, -4)
        columns = quadratures.permute(0, 3, 2, 1).flatten(1, 2)
        field = self.overlap_add(columns)[..., PADDING:PADDING + CHIRP_POINTS] / self.overlap
        wave = torch.view_as_complex(field.transpose(1, 2).contiguous())
        return wave.reshape(*coefficients.shape[:-2], CHIRP_POINTS)


class SpectralRollout(NamedTuple):
    origin: torch.Tensor
    reference: torch.Tensor
    carrier: torch.Tensor
    sigma: torch.Tensor
    edits: tuple[torch.Tensor, ...]
    noise: tuple[torch.Tensor, ...]
    prior: tuple[torch.Tensor, ...]


class PacketSpectralTransfer(nn.Module):
    """Estimate a signal prior and a cleaned measurement, then repeat with actual IQ feedback."""

    def __init__(self):
        super().__init__()
        self.baseline = LocalDirectionTransfer(free=False, regional=True).eval().requires_grad_(False)
        self.frame = OverlapFrame()
        width = 64
        self.stem = nn.Linear(8 * BINS + 1, width)
        self.position = nn.Parameter(torch.zeros(CHIRPS, FRAMES, 1, width))
        self.band = nn.Parameter(torch.zeros(BANDS, width))
        self.frequency = nn.Conv1d(width, width, 3, padding=1)
        self.context = AxialPacketLayer(width)
        self.norm = nn.LayerNorm(width)
        self.readout = nn.Linear(width, 4 * BINS + 1)
        nn.init.normal_(self.readout.weight, std=.002)
        nn.init.zeros_(self.readout.bias)
        self.register_buffer('chirp', nominal_chirp(), persistent=False)

    def normalize(self, wave, carrier, sigma):
        return self.frame.analysis(wave.unflatten(-1, (CHIRPS, CHIRP_POINTS)) * carrier.conj() / sigma)

    def proposals(self, current, noise, anchor, reference, step):
        cues = torch.cat(tuple(wave.unflatten(-1, (BANDS, BINS)) for wave in
                               (current, noise, anchor, reference)), dim=-1)
        stage = torch.full_like(cues[..., :1].real, step)
        state = self.stem(torch.cat((cues.real.asinh(), cues.imag.asinh(), stage), dim=-1))
        state = state + self.position + self.band
        bands = state.flatten(0, 2).transpose(1, 2)
        mixed = F.silu(self.frequency(bands)).transpose(1, 2).reshape_as(state)
        state = state + mixed
        batch, _, _, _, width = state.shape
        axial = state.permute(0, 3, 1, 2, 4).reshape(batch * BANDS, CHIRPS, FRAMES, width)
        context = self.context(axial).unflatten(0, (batch, BANDS)).permute(0, 2, 3, 1, 4)
        values = self.readout(self.norm(context))
        real_prior, imag_prior, real_noise, imag_noise, confidence = values.split((BINS,) * 4 + (1,), dim=-1)
        prior = 2. * torch.complex(real_prior.tanh(), imag_prior.tanh()).flatten(-2)
        noise_delta = 2. * torch.complex(real_noise.tanh(), imag_noise.tanh()).flatten(-2)
        share = (.5 + .4 * confidence.tanh()).expand_as(real_prior).flatten(-2)
        return prior, noise_delta, share

    def rollout(self, observed, anchor, base, old, radius, active):
        with torch.no_grad():
            origin = self.baseline(observed, anchor, base, old, radius, active)
            reference = base + origin
            carrier, sigma = carrier_frame(observed, base, self.chirp)
            aligned_noise = self.normalize(observed - reference, carrier, sigma)
            aligned_anchor = self.normalize(anchor - reference, carrier, sigma)
            aligned_reference = self.normalize(reference, carrier, sigma)
        current = torch.zeros_like(aligned_noise)
        edits, noise, priors = [], [], []
        for step in (0., 1.):
            prior, noise_delta, observed_share = self.proposals(
                current, aligned_noise, aligned_anchor, aligned_reference, step)
            posterior = (1. - observed_share) * prior - observed_share * noise_delta
            native = (self.frame.synthesis(posterior) * carrier * sigma).flatten(-2)
            edit = realize_edit(origin + native, base, old, radius, active)
            edits.append(edit)
            noise.append(aligned_noise + noise_delta)
            priors.append(prior)
            if step == 0.:
                current = self.normalize(edit - origin, carrier, sigma)
        return SpectralRollout(origin, reference, carrier, sigma, tuple(edits), tuple(noise), tuple(priors))

    def forward(self, observed, anchor, base, old, radius, active):
        return self.rollout(observed, anchor, base, old, radius, active).edits[-1]

    def source_components(self, output, observed, exact, feasible):
        with torch.no_grad():
            noise = self.normalize(observed - exact, output.carrier, output.sigma)
            prior = self.normalize(feasible - output.reference, output.carrier, output.sigma)
            noise_scale = noise.abs().square().mean(dim=(-1, -2, -3)).clamp_min(.05)
            prior_scale = prior.abs().square().mean(dim=(-1, -2, -3)).clamp_min(.05)
        noise_errors = tuple((guess - noise).abs().square().mean(dim=(-1, -2, -3)) / noise_scale
                             for guess in output.noise)
        prior_errors = tuple((guess - prior).abs().square().mean(dim=(-1, -2, -3)) / prior_scale
                             for guess in output.prior)
        return noise_errors, prior_errors
