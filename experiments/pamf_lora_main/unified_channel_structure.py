"""Factor a native coarse correction into main path, echoes and spectral cleanup."""

import torch
from torch import nn
from torch.nn import functional as F

from experiments.pamf_lora_main.unified_inherited_fusion import rms
from experiments.pamf_restoration.models import zero_output


class StructuredChannelCorrection(nn.Module):
    """Use features from both prior branches to condition explicit correction bases."""

    TOKENS = 32
    DELAYS = (-8, -2, 1, 2, 4, 8, 16, 32)
    LIMIT = .12

    def __init__(self):
        super().__init__()
        width = 24
        self.time = nn.Sequential(
            nn.Conv1d(8 + 2 * len(self.DELAYS), width, 5, padding=2), nn.SiLU(),
            nn.Conv1d(width, width, 5, padding=4, dilation=2), nn.SiLU(),
        )
        self.spectrum = nn.Sequential(
            nn.Conv1d(6, width, 5, padding=2), nn.SiLU(),
            nn.Conv1d(width, width, 5, padding=4, dilation=2), nn.SiLU(),
        )
        self.main = zero_output(nn.Conv1d(2 * width, 4, 1))
        self.echo = zero_output(nn.Conv1d(2 * width, 2 * len(self.DELAYS), 1))
        self.band = zero_output(nn.Conv1d(2 * width, 1, 1))

    def pool(self, value):
        return value.unflatten(-1, (self.TOKENS, -1)).mean(-1)

    @staticmethod
    def shifted(value, delay):
        if delay > 0:
            return F.pad(value[..., :-delay], (delay, 0))
        return F.pad(value[..., -delay:], (0, -delay))

    @staticmethod
    def extend(value, length):
        return F.interpolate(value, size=length, mode='linear', align_corners=False)

    def forward(self, raw, primary, secondary):
        scale = rms(primary)
        received, base = raw / scale, primary / scale
        other = secondary / rms(secondary)
        residual = received - base
        coherence = received * base.conj() / (received.abs() * base.abs()).clamp_min(1.e-6)
        time_features = [received.abs(), base.abs(), other.abs(), residual.abs(), coherence.real,
                         coherence.imag, base.abs().square(), residual.abs().clamp_max(4.).square()]
        taps = [self.shifted(base, delay) for delay in self.DELAYS]
        for tap in taps:
            correlation = residual * tap.conj()
            time_features.extend((correlation.real, correlation.imag))
        time = self.time(self.pool(torch.stack(time_features, 1).clamp(-8, 8)))

        a, b, c, e = (torch.fft.fft(x, norm='ortho') for x in (received, base, other, residual))
        spectral_agreement = a * b.conj() / (a.abs() * b.abs()).clamp_min(1.e-6)
        spectral_features = (*(x.abs().log1p() for x in (a, b, c, e)),
                             spectral_agreement.real, spectral_agreement.imag)
        spectrum = self.spectrum(self.pool(torch.stack(spectral_features, 1)))
        time_context = torch.cat((time, spectrum.mean(-1, keepdim=True).expand_as(time)), dim=1)
        band_context = torch.cat((spectrum, time.mean(-1, keepdim=True).expand_as(spectrum)), dim=1)
        length = raw.shape[-1]

        gain, phase, delay, dispersion = (.12 * self.extend(self.main(time_context), length).tanh()).unbind(1)
        derivative = .5 * (self.shifted(base, -1) - self.shifted(base, 1))
        main = torch.complex(gain, phase) * base + torch.complex(delay, dispersion) * derivative
        coefficients = .12 * self.extend(self.echo(time_context), length).tanh()
        real, imag = coefficients.chunk(2, dim=1)
        echoes = (torch.complex(real, imag) * torch.stack(taps, dim=1)).sum(1)
        gain = .12 * self.extend(self.band(band_context), length).squeeze(1).tanh()
        noise = torch.fft.ifft(gain * b, norm='ortho')

        correction = main + echoes + noise
        bounded = correction * (self.LIMIT / rms(correction)).clamp_max(1.)
        return scale * bounded
