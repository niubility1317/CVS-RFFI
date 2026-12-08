"""Joint packet prior in a carrier-aligned orthonormal IQ basis."""

from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from .w24_observation_residual import CHIRP_POINTS, nominal_chirp
from .w24_r31_native_transfer import realize_edit
from .w24_r31_wavelet import WAVELET_LEVELS, carrier_frame, haar_analysis, haar_synthesis


JOINT_ARMS = {'native_joint_direct': False, 'native_joint_precision': True}
JOINT_OBJECTIVE = 'r104_joint_carrier_packet_prior_v1'
TILE_POINTS = 2 ** WAVELET_LEVELS
BAND_WIDTHS = (1, 1, 2, 4, 8, 16)
EDGE_SPAN = 64
JOINT_METRICS = ('joint_prior_coeff_mse',)
PRECISION_METRICS = ('joint_observed_weight', 'joint_noise_log_power_mse')


def innovation_fields(wave):
    # Each zero-padded shift is confined to its own chirp.
    return wave, wave.conj(), F.pad(wave[..., 1:], (0, 1)), F.pad(wave[..., :-1], (1, 0))


def coefficient_tiles(wave):
    coarse, details = haar_analysis(wave.unflatten(-1, (-1, TILE_POINTS)))
    return torch.cat((coarse, *reversed(details)), dim=-1)


def signal_tiles(coeff):
    coarse, *details = coeff.split(BAND_WIDTHS, dim=-1)
    return haar_synthesis(coarse, tuple(reversed(details))).flatten(-2)


def band_power(coeff):
    return torch.stack(
        tuple(band.abs().square().mean(dim=-1) for band in coeff.split(BAND_WIDTHS, dim=-1)), dim=-1)


def observed_weight(log_prior, log_noise):
    return (log_prior - log_noise).sigmoid()


def measurement_mix(prior, observed, log_prior, log_noise):
    share = observed_weight(log_prior, log_noise)
    share = torch.cat(tuple(share[..., band:band + 1].expand(*share.shape[:-1], width)
                            for band, width in enumerate(BAND_WIDTHS)), dim=-1)
    return prior + share * (observed - prior)


class JointReadout(NamedTuple):
    edit: torch.Tensor
    frame: torch.Tensor
    sigma: torch.Tensor
    prior: torch.Tensor
    observed: torch.Tensor
    log_variances: torch.Tensor | None


def source_powers(out, target):
    exact = coefficient_tiles(target.unflatten(-1, (-1, CHIRP_POINTS)) * out.frame.conj() / out.sigma)
    return band_power(out.prior - exact), band_power(out.observed - exact)


def source_joint_cost(out, target, active):
    prior_error, noise_power = source_powers(out, target)
    per_packet = .15 * prior_error.log1p().mean(dim=(1, 2, 3))
    if out.log_variances is not None:
        calibrated_power = torch.stack((prior_error.detach(), noise_power), dim=-2)
        # Proper homogeneous complex Gaussian score for each prior and noise band.
        score = out.log_variances + calibrated_power * (-out.log_variances).exp()
        per_packet = per_packet + .03 * score.mean(dim=(1, 2, 3, 4))
    return (per_packet * active).sum() / active.sum().clamp_min(1)


def source_joint_metrics(out, target):
    prior_error, noise_power = source_powers(out, target)
    values = (prior_error.mean(dim=(1, 2, 3)),)
    if out.log_variances is not None:
        log_prior, log_noise = out.log_variances.unbind(-2)
        values += (observed_weight(log_prior, log_noise).mean(dim=(1, 2, 3)),
                   (log_noise - noise_power.clamp_min(.02).log()).square().mean(dim=(1, 2, 3)))
    return values


class AxialPacketLayer(nn.Module):
    """Share context across sample tiles and chirps without pooling their positions."""

    def __init__(self, width):
        super().__init__()
        self.time_norm = nn.LayerNorm(width)
        self.chirp_norm = nn.LayerNorm(width)
        self.time = nn.MultiheadAttention(width, 4, batch_first=True)
        self.chirp = nn.MultiheadAttention(width, 4, batch_first=True)
        self.ff = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2 * width),
                                nn.SiLU(), nn.Linear(2 * width, width))

    def forward(self, state):
        batch, chirps, tiles, width = state.shape
        time = self.time_norm(state).reshape(batch * chirps, tiles, width)
        state = state + self.time(time, time, time, need_weights=False)[0].reshape_as(state)
        chirp = self.chirp_norm(state).transpose(1, 2).reshape(batch * tiles, chirps, width)
        peers = self.chirp(chirp, chirp, chirp, need_weights=False)[0]
        state = state + peers.reshape(batch, tiles, chirps, width).transpose(1, 2)
        return state + self.ff(state)


class NativeJointRestoration(nn.Module):
    """Decode a complex signal prior, optionally fused with the observed coefficients."""

    def __init__(self, *, calibrated):
        super().__init__()
        width = 64
        self.stem = nn.Linear(6 * TILE_POINTS, width)
        self.tile_position = nn.Parameter(torch.zeros(CHIRP_POINTS // TILE_POINTS, width))
        self.chirp_position = nn.Parameter(torch.zeros(8, width))
        self.context = nn.Sequential(AxialPacketLayer(width), AxialPacketLayer(width))
        self.decode = nn.Sequential(nn.LayerNorm(2 * width), nn.Linear(2 * width, width), nn.SiLU())
        self.prior = nn.Linear(width, 2 * TILE_POINTS)
        nn.init.normal_(self.prior.weight, std=.005)
        nn.init.zeros_(self.prior.bias)
        self.variances = nn.Linear(width, 2 * len(BAND_WIDTHS)) if calibrated else None
        if self.variances is not None:
            nn.init.zeros_(self.variances.weight)
            nn.init.zeros_(self.variances.bias)
        self.register_buffer('chirp', nominal_chirp(), persistent=False)

    def details(self, observed, anchor, base, old, radius, active):
        frame, sigma = carrier_frame(observed, base, self.chirp)
        waves = tuple(w.unflatten(-1, (-1, CHIRP_POINTS)) * frame.conj() / sigma
                      for w in (observed - base, anchor - base, base))
        received, anchored, baseline = tuple(coefficient_tiles(wave) for wave in waves)
        features = torch.cat((received, anchored, baseline), dim=-1)
        local = self.stem(torch.cat((features.real.asinh(), features.imag.asinh()), dim=-1))
        position = self.chirp_position[:, None, :] + self.tile_position
        context = self.context(local + position)
        hidden = self.decode(torch.cat((local, context), dim=-1))
        real, imag = self.prior(hidden).chunk(2, dim=-1)
        prior = torch.complex(real, imag)
        proposal, log_variances = prior, None
        if self.variances is not None:
            logits = self.variances(hidden).unflatten(-1, (2, len(BAND_WIDTHS)))
            offset = logits.new_tensor((-.8, 0.)).reshape(2, 1)
            log_variances = 3. * (logits / 3.).tanh() + offset
            proposal = measurement_mix(prior, received, *log_variances.unbind(-2))
        update = (signal_tiles(proposal) * frame * sigma).flatten(-2)
        return JointReadout(realize_edit(update, base, old, radius, active), frame, sigma,
                            prior, received, log_variances)

    def forward(self, observed, anchor, base, old, radius, active):
        return self.details(observed, anchor, base, old, radius, active).edit
