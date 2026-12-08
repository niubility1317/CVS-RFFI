"""Estimate a same-chirp signal prior before combining it with the received IQ."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .w24_multiscale_phase import PhaseField, cap_chirp_edit
from .w24_observation_residual import CHIRP_POINTS, chirp_shape, nominal_chirp, offband_power


class ContextPrior(nn.Module):
    """Use interleaved native samples to predict the hidden signal and its variance."""

    def __init__(self, *, masked):
        super().__init__()
        self.masked = masked
        self.field = PhaseField(4, 3)
        parity = torch.arange(CHIRP_POINTS) % 2
        self.register_buffer('observed_masks', parity[None] == torch.arange(2)[:, None], persistent=False)
        self.register_buffer('chirp', nominal_chirp(), persistent=False)

    def field_inputs(self, visible, mask):
        """No held-out complex sample contributes to this interpolation or its scale."""
        count = mask.sum(-1, keepdim=True)
        scale = (visible.abs().square().sum(-1, keepdim=True) / count).clamp_min(1e-12).sqrt()
        re_im = torch.stack((visible.real, visible.imag), dim=1)
        local = F.avg_pool1d(re_im, 9, stride=1, padding=4)
        support = F.avg_pool1d(mask[:, None].to(local.dtype), 9, stride=1, padding=4).clamp_min(1e-6)
        re, im = (local / support).unbind(1)
        template = torch.complex(re, im)
        level = template.abs()
        axis = torch.where(level > 1e-8, template / level.clamp_min(1e-8), 1.)
        coordinates = visible * axis.conj() / scale
        features = torch.stack((coordinates.real.asinh(), coordinates.imag.asinh(),
                                (level / scale).log1p(), mask.to(level.dtype)), dim=1)
        return features, template, axis, scale

    def predict_prior(self, observed):
        dechirped = observed.unflatten(-1, (-1, CHIRP_POINTS)) * self.chirp.conj()
        masks = self.observed_masks if self.masked else torch.ones_like(self.observed_masks[:1])
        layout = (len(observed), dechirped.shape[1], len(masks), CHIRP_POINTS)
        mask = masks.expand(layout)
        visible = (dechirped.unsqueeze(-2) * mask).reshape(-1, CHIRP_POINTS)
        features, template, axis, scale = self.field_inputs(visible, mask.reshape_as(visible))
        u, v, logvar = self.field(features).unbind(1)
        mean = template + torch.complex(u, v) * axis * scale
        variance = scale.square() * (logvar - 6.).clamp(-12., 2.).exp()
        if self.masked:
            withheld = ~mask
            mean = (mean.reshape(layout) * withheld).sum(-2)
            variance = (variance.reshape(layout) * withheld).sum(-2)
        else:
            mean = mean.reshape_as(dechirped)
            variance = variance.reshape_as(dechirped.real)
        return (mean * self.chirp).flatten(-2), variance.flatten(-2)

    def forward(self, observed, _measured, anchor, removed, active):
        signal, variance = self.predict_prior(observed)
        noise = (offband_power(observed) / math.log(2.)).clamp_min(1e-8)[:, None]
        weight = noise / (variance + noise)
        posterior = observed + weight * (signal - observed)
        update = cap_chirp_edit(chirp_shape(posterior - anchor, anchor), .5 * removed)
        restored = torch.where(active[:, None], anchor + update, anchor)
        return restored, signal, variance
