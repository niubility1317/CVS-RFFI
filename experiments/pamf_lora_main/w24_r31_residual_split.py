"""Separate repeatable and current-observation LoRa IQ corrections after R31."""

import math

import torch
from torch import nn

from .w24_multiscale_phase import PhaseField
from .w24_observation_residual import CHIRP_POINTS, chirp_shape, offband_power


def split_target(reference, primary_correction, repeats):
    """Each replay passed through R31 at the same receive operator and AGC."""
    repeatable = reference - repeats.mean(0)
    return repeatable, primary_correction - repeatable


def constrain_parts(stable, innovation, anchor, removed, active):
    """Apply the same per-chirp gain projection and budget to both components."""
    stable, innovation = (chirp_shape(value, anchor).unflatten(-1, (-1, CHIRP_POINTS))
                          for value in (stable, innovation))
    parts = torch.stack((stable, innovation, stable + innovation))
    norm = torch.linalg.vector_norm(parts, dim=-1, keepdim=True).amax(0)
    radius = torch.linalg.vector_norm(removed.reshape_as(stable), dim=-1, keepdim=True)
    weight = (radius / norm.clamp_min(1e-12)).clamp_max(1.) * active[:, None, None]
    return (stable * weight).flatten(-2), (innovation * weight).flatten(-2)


class BiasInnovationResidual(nn.Module):
    """Estimate the shared correction from consensus and the innovation locally."""

    def __init__(self):
        super().__init__()
        self.shared = PhaseField(5, 2)
        self.local = PhaseField(10, 2)

    def forward(self, observed, measured, anchor, removed, active):
        anchor_chirps = anchor.unflatten(-1, (-1, CHIRP_POINTS))
        level = anchor_chirps.abs()
        axis = torch.where(level > 1e-8, anchor_chirps / level.clamp_min(1e-8), 1.)
        sigma = (offband_power(observed) / math.log(2.)).clamp_min(1e-6).sqrt()[:, None, None]
        physical = [(wave - anchor).reshape_as(anchor_chirps) * axis.conj() / sigma
                    for wave in (observed, measured)]
        features = torch.stack((*(part.asinh() for wave in physical for part in (wave.real, wave.imag)),
                                (level / sigma).log1p()), dim=2)
        packet = features.mean(1)
        consensus = self.shared(packet)[:, None].expand(-1, anchor_chirps.shape[1], -1, -1)
        local = self.local(torch.cat((features, features - packet[:, None]), dim=2).flatten(0, 1))
        local = local.unflatten(0, anchor_chirps.shape[:2])

        def waveform(values):
            a, b = values.tanh().unbind(2)
            return (torch.complex(a, b) * axis * sigma).flatten(-2)

        return constrain_parts(waveform(consensus), waveform(local), anchor, removed, active)
