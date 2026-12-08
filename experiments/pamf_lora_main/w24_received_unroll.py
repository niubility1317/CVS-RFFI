"""Two bounded learned residual steps in the received IQ domain."""

import math

import torch
from torch import nn

from experiments.pamf_restoration.models import complex_iq, pair

from .w24_multiscale_phase import PhaseField, cap_chirp_edit
from .w24_observation_residual import CHIRP_POINTS, chirp_shape, nominal_chirp, offband_power, peer_reference


def constrain_received_edit(edit, anchor, removed):
    return cap_chirp_edit(chirp_shape(edit, anchor), removed)


class ReceivedResidualUnroll(nn.Module):
    """Share the time-frequency update across stages while retaining the original anchor."""

    def __init__(self):
        super().__init__()
        self.temporal = PhaseField(10, 2)
        self.spectral = PhaseField(8, 2, circular=True)
        self.register_buffer('chirp', nominal_chirp(), persistent=False)
        self.register_buffer('bins', torch.arange(CHIRP_POINTS), persistent=False)

    constrain = staticmethod(constrain_received_edit)

    def forward(self, observed, anchor, removed):
        y, base = (x.unflatten(-1, (-1, CHIRP_POINTS)) for x in (observed, anchor))
        proxy = removed.unflatten(-1, (-1, CHIRP_POINTS))
        sigma = (offband_power(observed) / math.log(2)).clamp_min(1e-5).sqrt()[:, None, None]
        level = sigma.log().expand_as(base.real)
        amplitude = base.abs()
        axis = torch.where(amplitude > 1e-8, base / amplitude.clamp_min(1e-8), 1.)

        def spectrum(x):
            return torch.fft.fft(x * self.chirp.conj(), norm='ortho')

        carrier = spectrum(base)
        center = carrier.abs().argmax(-1, keepdim=True)
        indices = (self.bins + center) % CHIRP_POINTS
        peak = carrier.gather(-1, center)
        frame = torch.where(peak.abs() > 1e-8, peak / peak.abs().clamp_min(1e-8), 1.)

        def time_features(x):
            return pair((x * axis.conj() / sigma).flatten(0, 1)).asinh()

        def spectral_features(x):
            return pair((x.gather(-1, indices) * frame.conj() / sigma).flatten(0, 1)).asinh()

        # Both steps observe the same measurement and the same estimated noise budget.
        accumulated = torch.zeros_like(base)
        states = []
        for stage in (0., 1.):
            current = base + accumulated
            peer, reliability = peer_reference(current)
            phase = torch.full_like(level, stage)
            time_context = torch.stack(((amplitude / sigma).log1p(), level, reliability, phase), dim=-2).flatten(0, 1)
            time_inputs = (time_features(y - current), time_features(accumulated), time_features(peer - current))
            temporal = self.temporal(torch.cat((*time_inputs, time_context), dim=1)).tanh()
            time_edit = complex_iq(temporal).reshape_as(base) * axis * sigma

            band_context = torch.stack((level, phase), dim=-2).flatten(0, 1)
            band_inputs = (spectral_features(carrier), spectral_features(spectrum(proxy - accumulated)),
                           spectral_features(spectrum(peer - current)))
            spectral = self.spectral(torch.cat((*band_inputs, band_context), dim=1)).tanh()
            aligned = complex_iq(spectral).reshape_as(carrier) * frame * sigma
            shifted = aligned.gather(-1, (self.bins - center) % CHIRP_POINTS)
            frequency_edit = torch.fft.ifft(shifted, norm='ortho') * self.chirp

            update = (accumulated + time_edit + frequency_edit).flatten(-2)
            accumulated = self.constrain(update, anchor, removed).reshape_as(base)
            states.append(anchor + accumulated.flatten(-2))
        return tuple(states)
