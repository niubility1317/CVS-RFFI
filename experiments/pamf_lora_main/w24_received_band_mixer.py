"""Fuse complex LoRa corrections by carrier-relative band in the received IQ domain."""

import math

import torch
from torch import nn

from .w24_native_full import EDGE
from .w24_observation_residual import CHIRP_POINTS, carrier_band_masks, nominal_chirp, offband_power


BANDS, DONORS, FEATURES = 3, 2, 12


class ReceivedBandMixer(nn.Module):
    """Learn a gated convex mix in each band, including zero correction."""

    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(2 * FEATURES, 32), nn.SiLU(), nn.Linear(32, 32),
                                     nn.SiLU(), nn.Linear(32, DONORS + 1))
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)
        self.register_buffer('chirp', nominal_chirp(), persistent=False)
        self.register_buffer('band_id', torch.eye(BANDS), persistent=False)

    def fields(self, anchor, removed, estimates):
        base, noise = (wave.unflatten(-1, (-1, CHIRP_POINTS)) for wave in (anchor, removed))
        candidates = torch.stack([(wave - anchor).reshape_as(base) for wave in estimates], dim=-2)

        def spectral(value):
            return torch.fft.fft(value * self.chirp.conj(), norm='ortho')

        reference, innovation = spectral(base), spectral(noise)
        bands = torch.stack(carrier_band_masks(reference), dim=-2)
        pieces = bands.unsqueeze(-2) * spectral(candidates).unsqueeze(-3)
        sigma = (offband_power(anchor + removed) / math.log(2)).clamp_min(1e-5).sqrt()[:, None, None]
        nominal_power = sigma.square()
        reference_energy = (bands * reference.unsqueeze(-2)).abs().square().mean(-1)
        noise_power = (bands * innovation.unsqueeze(-2)).abs().square().mean(-1)
        power = pieces.abs().square().mean(-1)
        cross = (pieces.conj() * innovation.unsqueeze(-2).unsqueeze(-2)).real.mean(-1)
        agreement = (pieces[..., 0, :].conj() * pieces[..., 1, :]).real.mean(-1)
        band_ids = self.band_id.expand(len(base), base.shape[1], -1, -1)
        scalars = (sigma.log().expand_as(reference_energy), (base.abs().mean(-1, keepdim=True) / sigma).log1p()
                   .expand_as(reference_energy), (reference_energy / nominal_power).log1p(),
                   (noise_power / nominal_power).log1p(),
                   *((power / nominal_power.unsqueeze(-1)).log1p().unbind(-1)),
                   *((cross / (power * noise_power.unsqueeze(-1)).sqrt().clamp_min(1e-10)).unbind(-1)),
                   agreement / power.prod(-1).sqrt().clamp_min(1e-10))
        features = torch.cat((torch.stack(scalars, dim=-1), band_ids), dim=-1)

        # The sum of the bandwise maximum energies bounds every permitted mix.
        support = (power.amax(-1).sum(-1) * CHIRP_POINTS).sqrt()
        radius = noise.norm(dim=-1)
        factor = (radius / support.clamp_min(1e-12)).clamp_max(1.)
        basis = (torch.fft.ifft(pieces, norm='ortho') * self.chirp).flatten(-3, -2)
        unit = base.unsqueeze(-2)
        coefficient = (basis * unit.conj()).sum(-1, keepdim=True)
        coefficient = coefficient / unit.abs().square().sum(-1, keepdim=True).clamp_min(1e-12)
        basis = (basis - unit * coefficient) * factor[..., None, None]
        return features, basis

    def forward(self, features):
        packet = features.mean(1, keepdim=True).expand_as(features)
        values = self.network(torch.cat((features, packet), dim=-1))
        local = values[..., :DONORS].softmax(-1) * values[..., DONORS:].clamp(0, 1)
        return local.mean(-2, keepdim=True).expand_as(local), local

    @staticmethod
    def reconstruct(anchor, basis, weight):
        edit = (basis * weight.flatten(-2).unsqueeze(-1)).sum(-2).flatten(-2)
        return anchor + edit


def band_quadratic(frontend, anchor, basis, exact):
    """Build the exact center/native squared-risk change for all controls."""
    error = exact - anchor
    batch, chirps, directions, points = basis.shape
    own_chirp = torch.eye(chirps, dtype=basis.real.dtype, device=basis.device)
    responses = []
    for source in range(chirps):
        # W24's FIR overlaps adjacent chirps. Each unweighted basis direction
        # must traverse the full aperture from its own native input positions.
        packet = basis[:, source, :, None] * own_chirp[source, None, :, None]
        wave = packet.reshape(batch * directions, chirps * points)
        response = frontend.aperture(wave)[..., :-2 * EDGE].reshape(batch, directions, -1)
        responses.append(response)
    visible_basis = torch.cat(responses, dim=1)
    visible_error = frontend.aperture(error)[..., :-2 * EDGE].flatten(1)

    def moments(direction, target):
        gram = (direction.conj() @ direction.transpose(-2, -1)).real / direction.shape[-1]
        cross = (direction.conj() * target.unsqueeze(-2)).real.mean(-1)
        return gram, cross, target.abs().square().mean(-1)

    native_gram, native_cross, native_power = moments(basis, error.unflatten(-1, (chirps, points)))
    native_gram = torch.einsum('bcij,cd->bcidj', native_gram, own_chirp).reshape(batch, chirps * directions, -1)
    native = native_gram / chirps, native_cross.flatten(1) / chirps, native_power.mean(-1)
    center = moments(visible_basis, visible_error)
    gram, cross, power = (.25 * a + .75 * b for a, b in zip(native, center, strict=True))
    power = power + 1e-5
    return gram / power[..., None, None], cross / power[..., None]


def band_risk(weight, quadratic):
    gram, cross = quadratic
    weight = weight.flatten(1)
    return (weight * ((gram @ weight.unsqueeze(-1)).squeeze(-1) - 2 * cross)).sum(-1)


def minimize_band_risk(quadratic):
    """Source-only projected solution with the same per-band feasible weights."""
    gram, cross = quadratic
    step = gram.abs().sum(-1).amax(-1, keepdim=True).clamp_min(1e-8).reciprocal()
    weight = torch.zeros_like(cross)
    for _ in range(48):
        slope = ((gram @ weight.unsqueeze(-1)).squeeze(-1) - cross) * step
        candidate = (weight - slope).reshape(len(weight), -1, BANDS, DONORS)
        positive = candidate.clamp_min(0)
        left, right = candidate.unbind(-1)
        first = (.5 * (1 + left - right)).clamp(0, 1)
        projected = torch.stack((first, 1 - first), dim=-1)
        weight = torch.where(positive.sum(-1, keepdim=True) <= 1, positive, projected).flatten(1)
    return weight.reshape(len(weight), -1, BANDS, DONORS)
