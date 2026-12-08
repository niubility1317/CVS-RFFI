"""Learn new complex LoRa corrections beyond the frozen band-mixing directions."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .w24_multiscale_phase import cap_chirp_edit
from .w24_observation_residual import CHIRP_POINTS, chirp_shape, nominal_chirp, offband_power
from .w24_received_unroll import constrain_received_edit


def projection_frame(anchor, basis):
    """Orthonormal real span after removing complex gain from every direction."""
    # The small Gram system squares the condition number of nearly collinear directions.
    a = anchor.unflatten(-1, (-1, CHIRP_POINTS)).unsqueeze(-2).to(torch.complex128)
    precise = basis.to(torch.complex128)
    overlap = (precise * a.conj()).sum(-1, keepdim=True) / a.abs().square().sum(-1, keepdim=True).clamp_min(1e-12)
    eligible = precise - a * overlap
    gram = (eligible @ eligible.mH).real
    eigenvalue, eigenvector = torch.linalg.eigh(gram)
    cutoff = 1e-5 * eigenvalue[..., -1:].clamp_min(0.) + 1e-12
    inverse = torch.where(eigenvalue > cutoff, eigenvalue.clamp_min(1e-12).rsqrt(), 0.)
    frame = (eigenvector.mT.to(eligible.dtype) @ eligible) * inverse.unsqueeze(-1)
    return frame.to(basis.dtype)


def span_component(wave, frame):
    coordinates = (wave.unflatten(-1, (-1, CHIRP_POINTS)).unsqueeze(-2) * frame.conj()).real.sum(-1, keepdim=True)
    return (frame * coordinates).sum(-2).flatten(-2)


class ReceivedComplement(nn.Module):
    """A local and wide-context predictor in the anchor's pointwise IQ frame."""

    constrain = staticmethod(constrain_received_edit)

    def __init__(self):
        super().__init__()
        self.local = nn.Sequential(nn.Conv2d(8, 24, (3, 7), padding=(1, 3)), nn.SiLU(),
                                   nn.Conv2d(24, 24, (1, 7), padding=(0, 3)), nn.SiLU())
        self.wide = nn.Sequential(nn.Conv2d(8, 32, (3, 7), padding=(1, 3)), nn.SiLU(),
                                  nn.Conv2d(32, 32, (3, 7), dilation=(1, 4), padding=(1, 12)), nn.SiLU(),
                                  nn.Conv2d(32, 24, (3, 7), dilation=(1, 16), padding=(1, 48)), nn.SiLU())
        self.output = nn.Conv2d(48, 2, (1, 5), padding=(0, 2))
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)
        self.register_buffer('chirp', nominal_chirp(), persistent=False)

    def missing(self, edit, anchor, removed, frame):
        edit = chirp_shape(edit, anchor)
        return cap_chirp_edit(edit - span_component(edit, frame), removed)

    def forward(self, observed, anchor, removed, front, frame):
        base = anchor.unflatten(-1, (-1, CHIRP_POINTS))
        level = base.abs()
        axis = torch.where(level > 1e-8, base / level.clamp_min(1e-8), 1.)
        sigma = (offband_power(observed) / math.log(2)).clamp_min(1e-5).sqrt()[:, None, None]

        def local_coordinates(wave):
            aligned = wave.reshape_as(base) * axis.conj() / sigma
            return aligned.real.asinh(), aligned.imag.asinh()

        tone = axis * self.chirp.conj()
        increment = tone[..., 1:] * tone[..., :-1].conj()
        increment = torch.cat((increment[..., :1], increment), dim=-1)
        inputs = torch.stack((*local_coordinates(observed - anchor), *local_coordinates(anchor - front),
                              increment.real - 1., increment.imag, (level / sigma).log1p(),
                              sigma.log().expand_as(level)), dim=1)
        local = self.local(inputs)
        wide = self.wide(F.avg_pool2d(inputs, (1, 8)))
        wide = F.interpolate(wide, size=base.shape[-2:], mode='bilinear', align_corners=False)
        u, v = self.output(torch.cat((local, wide), dim=1)).tanh().unbind(1)
        proposal = (torch.complex(u, v) * axis * sigma).flatten(-2)
        return anchor + self.missing(proposal, anchor, removed, frame), anchor + self.constrain(proposal, anchor, removed)
