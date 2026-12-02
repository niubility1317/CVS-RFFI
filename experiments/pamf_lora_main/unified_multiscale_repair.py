"""Two-resolution complex residual synthesis around a native strong recovery."""

import torch
from torch import nn
from torch.nn import functional as F

from experiments.pamf_lora_main.unified_crossband_spectral import ComplexPointwise, activate
from experiments.pamf_lora_main.unified_inherited_fusion import rms


WINDOWS = (16, 64)
RMS_LIMIT = .20


def windows(wave, taper):
    hop = taper.numel() // 2
    return F.pad(wave, (hop, hop)).unfold(-1, 2 * hop, hop) * taper


def join_windows(frames, taper):
    hop = taper.numel() // 2
    tapered = frames * taper
    return (tapered[:, :-1, hop:] + tapered[:, 1:, :hop]).flatten(1)


def bounded(edit, limit):
    return edit * (limit / rms(edit)).clamp_max(1.)


class ComplexStencil(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.dilation = dilation
        self.kernel = nn.Conv2d(width, 2 * width, 3, dilation=dilation, bias=False)

    def forward(self, wave):
        d = self.dilation
        packed = torch.cat((wave.real, wave.imag), dim=0)
        packed = F.pad(F.pad(packed, (d, d, 0, 0), mode='circular'), (0, 0, d, d))
        a, b = self.kernel(packed).chunk(2, dim=0)
        rr, ir = a.chunk(2, dim=1)
        ri, ii = b.chunk(2, dim=1)
        return torch.complex(rr - ii, ir + ri)


class MultiscaleRepair(nn.Module):
    """The same complex filters act on short and long time-frequency windows."""

    def __init__(self):
        super().__init__()
        for n in WINDOWS:
            self.register_buffer(f'taper_{n}', torch.hann_window(n, periodic=True).sqrt(), persistent=False)
        width = 12
        self.encode = ComplexPointwise(3, width)
        self.stencils = nn.ModuleList(ComplexStencil(width, dilation) for dilation in (1, 2))
        self.output = ComplexPointwise(width, 1, zero=True)

    def at_resolution(self, received, reference, alternate, taper):
        raw, strong, other = (torch.fft.fft(windows(x, taper), norm='ortho') for x in (received, reference, alternate))
        time = torch.arange(strong.shape[-2], device=strong.device).remainder(2)
        bins = torch.arange(taper.numel(), device=strong.device).remainder(2)
        phase = (1 - 2 * time[:, None] * bins).to(strong.real.dtype)
        context = torch.stack((strong, raw - strong, other - strong), dim=1) * phase
        hidden = activate(self.encode(context))
        for layer in self.stencils:
            hidden = hidden + .5 * activate(layer(hidden))
        spectrum = self.output(hidden).squeeze(1) * phase
        return join_windows(torch.fft.ifft(spectrum, norm='ortho'), taper)

    def correction(self, received, reference, alternate):
        scale = rms(reference)
        normalized = (received / scale, reference / scale, alternate / scale)
        short = self.at_resolution(*normalized, self.taper_16)
        long = self.at_resolution(*normalized, self.taper_64)
        return scale * bounded(.5 * (short + long), RMS_LIMIT)

    def readouts(self, received, reference, alternate):
        edit = self.correction(received, reference, alternate)
        return reference + .5 * edit, reference + edit

    def forward(self, received, reference, alternate):
        return reference + self.correction(received, reference, alternate)


def clean_proposals(reference, clean, taper):
    """Construct legal source-only amplitude and phase-aware clean references."""
    scale = rms(reference)
    normalized_ref = reference / scale
    observed = windows(normalized_ref, taper)
    matched = windows(clean / rms(clean), taper)
    alignment = (observed * matched.conj()).sum(-1, keepdim=True)
    direction = torch.where(alignment.abs() > 1.e-7,
                            alignment / alignment.abs().clamp_min(1.e-7), 1.)
    phase_edit = join_windows(matched * direction, taper) - normalized_ref
    a, c = (torch.fft.fft(x, norm='ortho') for x in (observed, matched))
    gain = ((c.abs() + .05) / (a.abs() + .05)).clamp(.5, 1.5)
    amplitude = join_windows(torch.fft.ifft(a * (gain - 1.), norm='ortho'), taper)
    return torch.stack([reference + scale * bounded(edit, limit) for limit in (.08, RMS_LIMIT)
                        for edit in (amplitude, phase_edit)], dim=1)
