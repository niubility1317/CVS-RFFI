"""WiSig adapter for the five W24 input paths. All offsets are original IQ samples."""
import torch
from torch import nn

from .plan import ARMS


def unit(z):
    return z / z.abs().clamp_min(1e-8)


class ShortTraining(nn.Module):
    def __init__(self, arm, response):
        super().__init__()
        if arm not in ARMS:
            raise ValueError('Unregistered W24 input')
        self.arm = arm
        # Same 320 possible delays of the public L-STF as the base PAMF reader.
        bank = torch.complex(response.bank_real.float(), response.bank_imag.float())
        if bank.shape != (320, 20):
            raise ValueError('Expected the original WiSig reference bank')
        self.register_buffer('bank', bank, persistent=False)
        self.register_buffer('n', torch.arange(204, dtype=torch.float32), persistent=False)
        self.register_buffer('hann', torch.hann_window(16), persistent=False)

    def forward(self, x):
        if x.ndim != 3 or x.shape[1:] != (2, 256):
            raise ValueError('Expected a single original IQ record of length 256')
        z = torch.complex(x[:, 0, :204], x[:, 1, :204])
        cross = (z[:, 100:160] * z[:, 80:140].conj()).sum(1)
        omega = torch.atan2(cross.imag, cross.real + 1e-12) / 20
        a = -omega[:, None] * self.n
        corrected = z * torch.complex(a.cos(), a.sin())
        packet = corrected[:, 80:160].reshape(-1, 4, 20).mean(1)
        if self.arm in ('public', 'hybrid'):
            index = (packet @ self.bank.conj().T).abs().argmax(1)
            public = self.bank[index]
        template = public if self.arm == 'public' else packet
        base = template.repeat(1, 11)[:, :204]
        dephased = corrected * unit(base).conj()
        # s=20,40,...,160. Each period uses real context [s-20,s+44).
        windows = dephased.unfold(1, 64, 20)
        gain = windows[:, :, 20:40].mean(-1)
        phase = gain / gain.abs().clamp_min(1e-5)
        d2 = phase[:, 2:] * phase[:, :-2] * phase[:, 1:-1].conj().square()
        curvature = torch.cat((d2.real, d2.imag), dim=1)
        rms = corrected.unfold(1, 64, 20).abs().square().mean(-1, keepdim=True).clamp_min(1e-6).sqrt()
        if self.arm == 'residual':
            windows = windows - base.abs().unfold(1, 64, 20)
        aligned = windows * phase.conj()[:, :, None] / rms
        traces = torch.stack((aligned.real, aligned.imag, windows.abs() / rms), dim=2)
        # 16-point Hann, hop 8 on 64 real positions. Keep W24's two input planes.
        local = (aligned - aligned.mean(-1, keepdim=True)).unfold(-1, 16, 8)
        power = torch.fft.fftshift(torch.fft.fft(local * self.hann), dim=-1).abs().square()
        log = (power / 16 + 1e-5).log()
        change = (log[..., 1:, :] - log[..., :-1, :]).clamp(-8., 8.)
        spectrum = torch.stack((log[..., 1:, :].mean(1), change.mean(1)), 1)
        if self.arm == 'hybrid':
            dephased = corrected * unit(public.repeat(1, 11)[:, :204]).conj()
        # A short period lasts only 20 samples. Use overlapping native windows
        # [s,s+24), [s-4,s+20) so each junction remains a real one-step pair.
        left = dephased[:, 20:184].unfold(1, 24, 20)
        right = dephased[:, 16:180].unfold(1, 24, 20)
        edges = torch.stack((left, right), 2)
        steps = unit(edges[..., 1:] * edges[..., :-1].conj())
        start, end = left[:, 1:, 0], right[:, :-1, -1]
        junction = unit(start * end.conj())
        ratio = start.abs().clamp_min(1e-5).log() - end.abs().clamp_min(1e-5).log()
        boundary = torch.cat((steps.imag.flatten(1), junction.real, junction.imag, ratio), 1)
        return traces, spectrum, curvature, boundary
