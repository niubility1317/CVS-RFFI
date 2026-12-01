"""Native measurement preconditioning before the original full recovery stage."""

import torch
from torch import nn
from torch.nn import functional as F

from experiments.pamf_lora_main.unified_coarse_fusion import native_coarse_frames
from experiments.pamf_lora_main.unified_inherited_fusion import rms
from experiments.pamf_lora_main.unified_native_engine import validate_native_iq
from experiments.pamf_restoration.models import complex_iq, pair, zero_output


def retime(values, delay, clock):
    length = values.shape[-1]
    time = torch.arange(length, device=values.device, dtype=values.real.dtype)
    coordinate = time + delay + clock * (time * (2. / (length - 1)) - 1.)
    valid = (coordinate >= 0.) & (coordinate <= length - 1)
    lower = coordinate.floor()
    fraction = coordinate - lower
    index = lower.to(torch.long)
    left = values.gather(1, index.clamp(0, length - 1))
    right = values.gather(1, (index + 1).clamp(0, length - 1))
    return torch.where(valid, left + fraction * (right - left), values)


class NativeChannelInverse(nn.Module):
    """Estimate a smooth main path and a bounded inverse of receiver disturbances."""

    BANDS = 32
    TAPS = (1, 2, 4, 8, 16, 24, 32)

    def __init__(self):
        super().__init__()
        width = 24
        self.temporal = nn.Sequential(
            nn.Conv1d(12, width, 5, padding=2), nn.SiLU(),
            nn.Conv1d(width, width, 5, padding=4, dilation=2), nn.SiLU(),
        )
        self.spectral = nn.Sequential(
            nn.Conv1d(7, width, 5, padding=2), nn.SiLU(),
            nn.Conv1d(width, width, 5, padding=4, dilation=2), nn.SiLU(),
        )
        self.motion = nn.Sequential(
            nn.Linear(2 * width * 4, 48), nn.SiLU(), zero_output(nn.Linear(48, 6 + 2 * len(self.TAPS))),
        )
        self.gain = zero_output(nn.Conv1d(2 * width, 2, 1))

    def pool(self, value):
        return value.unflatten(-1, (self.BANDS, -1)).mean(-1)

    @staticmethod
    def correlation(a, b):
        return a * b.conj() / (a.abs() * b.abs()).clamp_min(1.e-6)

    @staticmethod
    def lag(x, count):
        return F.pad(x[:, :-count], (count, 0))

    def forward(self, raw, primary, alternate):
        scale = rms(raw)
        y, p, q = raw / scale, primary / rms(primary), alternate / rms(alternate)
        time = [y.abs(), p.abs(), q.abs(), (y - p).abs()]
        for a, b in ((y, p), (y, q), (y, self.lag(y, 1)), (y, self.lag(y, 16))):
            corr = self.correlation(a, b)
            time.extend((corr.real, corr.imag))
        time = self.temporal(self.pool(torch.stack(time, 1)).clamp(-8., 8.))
        fy, fp, fq = (torch.fft.fft(x, norm='ortho') for x in (y, p, q))
        spectrum = [f.abs().log1p() for f in (fy, fp, fq, fy - fp, fy - fq)]
        agreement = self.correlation(fy, fp)
        spectrum.extend((agreement.real, agreement.imag))
        bands = self.spectral(self.pool(torch.stack(spectrum, 1)).clamp(-8., 8.))
        channels = torch.cat((time, bands), 1).unflatten(-1, (4, -1)).mean(-1)
        params = self.motion(channels.flatten(1)).tanh()
        delay, clock, linear, quadratic, re, im = params[:, :6].split(1, 1)

        grid = torch.linspace(-1., 1., raw.shape[-1], device=raw.device, dtype=raw.real.dtype)
        aligned = retime(y, 24. * delay, 1.5 * clock)
        angle = 4. * linear * grid + 3. * quadratic * grid.square()
        aligned = aligned * torch.polar(torch.ones_like(angle), angle)
        image_frame = y.square().mean(1, keepdim=True)
        image = .20 * torch.complex(re, im) * image_frame / (image_frame.abs() + 1.e-6)
        aligned = (aligned - image * aligned.conj()) / (1. - image.abs().square())
        a, b = params[:, 6:].chunk(2, 1)
        taps = .16 * torch.complex(a, b)
        taps = taps * (.65 / taps.abs().sum(1, keepdim=True).clamp_min(1.e-6)).clamp_max(1.)
        result = aligned
        for _ in range(2):
            echo = sum(taps[:, index:index+1] * self.lag(result, delay)
                       for index, delay in enumerate(self.TAPS))
            result = aligned - echo

        context = torch.cat((bands, time.mean(-1, keepdim=True).expand_as(bands)), 1)
        envelope, strength = F.interpolate(self.gain(context), size=raw.shape[-1],
                                            mode='linear', align_corners=False).tanh().unbind(1)
        measured = torch.fft.fft(result, norm='ortho')
        db = measured.abs().clamp_min(1.e-5).log()
        background = F.avg_pool1d(db[:, None], kernel_size=9, stride=1, padding=4,
                                  count_include_pad=False)[:, 0]
        peak = (db - background).clamp(0., 3.)
        multiplier = (.40 * envelope - .55 * strength * peak).exp()
        cleaned = result + torch.fft.ifft(measured * (multiplier - 1.), norm='ortho')
        # Apply the estimated difference to the exact original sample grid at identity.
        return raw + scale * (cleaned - y)


class NativeInverseCascade(nn.Module):
    """Both native coarse paths condition one inverse, followed by a full native arm."""

    def __init__(self, model, anchor):
        super().__init__()
        if anchor not in (1, 2):
            raise ValueError('Expected a source-selected native strong branch')
        self.model = model
        self.anchor = anchor
        self.inverse = NativeChannelInverse()

    def precondition(self, raw):
        _, _, local, unfolded = native_coarse_frames(self.model, raw)
        if self.anchor == 1:
            return self.inverse(raw, local, unfolded)
        return self.inverse(raw, unfolded, local)

    def full(self, raw):
        if self.anchor == 1:
            restored, _ = self.model.packet(raw, static_band=True)
            return restored, torch.isfinite(restored).all()
        restored, _, valid = self.model.physical.solve(raw, reuse_innovation=True)
        return restored, valid

    def readouts(self, raw):
        inverse = self.precondition(raw)
        output, valid = self.full(inverse)
        return inverse, output, valid & torch.isfinite(inverse).all()

    def forward(self, received):
        validate_native_iq(received)
        paired = received.ndim == 3
        raw = complex_iq(received) if paired else received
        _, output, valid = self.readouts(raw)
        if not bool(valid):
            raise FloatingPointError('Invalid native measurement inverse')
        return pair(output) if paired else output
