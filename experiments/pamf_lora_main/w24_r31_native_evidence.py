"""Use signed native receive details that the W24 aperture does not observe."""

import torch
from torch import nn

from .w24_aperture_reliability import InvisibleIQ
from .w24_observation_residual import CHIRP_POINTS
from .w24_r31_aperture_complement import EDGE


ARMS = ('native_power', 'native_signed')
CHANNELS = 6
SIGNED_CHANNELS = 4


class NativeEvidence(nn.Module):
    def __init__(self, frontend):
        super().__init__()
        chirps = len(frontend.indices)
        self.invisible = InvisibleIQ(frontend.indices, frontend.taps, frontend.edges,
                                     width=chirps * CHIRP_POINTS)
        taps = frontend.taps.expand_as(frontend.indices)
        centers = frontend.indices.gather(-1, taps.abs().argmax(-1, keepdim=True)).squeeze(-1)
        first, last = frontend.edges.split(EDGE, dim=-1)
        # Native edge samples are visible. Read the adjacent interior for edge context.
        sites = torch.cat((centers, first + EDGE, last - EDGE), dim=-1)
        starts = torch.arange(chirps, device=sites.device)[:, None] * CHIRP_POINTS
        sites = sites.clamp(starts + EDGE + 1, starts + CHIRP_POINTS - EDGE - 2)
        self.register_buffer('samples', sites[..., None] + sites.new_tensor((-1, 1)), persistent=False)

    @torch.no_grad()
    def forward(self, received, anchor, sigma):
        hidden = self.invisible(received)[:, self.samples] / sigma[..., None]
        reference = anchor[:, self.samples]
        aligned = hidden * (reference.conj() / reference.abs().clamp_min(1e-8))
        cues = torch.cat((hidden.abs().log1p(), aligned.real.asinh(), aligned.imag.asinh()), dim=-1)
        return cues.movedim(-1, -2)


def inputs_for_arm(inputs, arm):
    if arm == 'native_power':
        features, *physics = inputs
        signed = features[:, :, -SIGNED_CHANNELS:]
        features = torch.cat((features[:, :, :-SIGNED_CHANNELS], torch.zeros_like(signed)), dim=2)
        return features, *physics
    return inputs
