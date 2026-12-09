"""Length-agnostic recoverers conditioned on the frozen single-packet observer."""

import torch
from torch import nn
from torch.nn import functional as F


METHODS = ('time_frequency', 'attention', 'unrolled', 'flow')
FEATURES = 14


def iq(z):
    return torch.stack((z.real, z.imag), dim=1)


def complex_wave(z):
    return torch.complex(z[:, 0].float(), z[:, 1].float())


def fir_indices(length, radius, device):
    positions = torch.arange(length, device=device)[:, None] + torch.arange(-radius, radius + 1, device=device)
    positions = positions.abs()
    return torch.where(positions >= length, 2 * length - 2 - positions, positions)


def receive(wave, taps, index):
    return (wave[:, index] * taps[:, None]).sum(-1)


def adjoint(wave, taps, index):
    contribution = wave[:, :, None] * taps[:, None].conj()
    destination = index.flatten()[None].expand(wave.shape[0], -1)
    return torch.zeros_like(wave).scatter_add(1, destination, contribution.flatten(1))


class TemporalBlock(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.norm = nn.GroupNorm(8, width)
        self.local = nn.Conv1d(width, width, 7, padding=3*dilation, dilation=dilation, groups=width)
        self.mix = nn.Conv1d(width, 2*width, 1)
        self.finish = nn.Conv1d(width, width, 1)

    def forward(self, x):
        value, gate = self.mix(self.local(self.norm(x))).chunk(2, dim=1)
        return x + self.finish(F.silu(value) * gate.sigmoid())


class LongContext(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.pool = nn.Conv1d(width, width, 32, stride=32)
        self.position = nn.Conv1d(width, width, 5, padding=2, groups=width)
        self.norm = nn.LayerNorm(width)
        self.attention = nn.MultiheadAttention(width, 4, batch_first=True)
        self.return_to_local = nn.Conv1d(width, width, 1)

    def forward(self, x):
        reduced = self.pool(x)
        candidate = self.norm((reduced + self.position(reduced)).transpose(1, 2))
        mixed, _ = self.attention(candidate, candidate, candidate, need_weights=False)
        context = self.return_to_local(mixed.transpose(1, 2))
        return x + F.interpolate(context, size=x.shape[-1], mode='linear', align_corners=False)


class TimeFrequencyContext(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.spectrum = nn.Sequential(nn.Conv1d(4, width, 7, padding=3), nn.SiLU(),
                                      nn.Conv1d(width, width, 5, padding=2), nn.SiLU(), nn.Conv1d(width, 2, 1))
        self.mix = nn.Conv1d(2, width, 5, padding=2)

    def forward(self, x, reference, suggestion):
        horizon = 128
        # Complex STFT uses both spectral halves. Power-gain weights stay real.
        window = torch.hann_window(horizon, device=reference.device)
        ref = torch.stft(reference, horizon, hop_length=64, window=window, onesided=False, return_complex=True)
        corr = torch.stft(suggestion, horizon, hop_length=64, window=window, onesided=False, return_complex=True)
        signals = torch.stack((ref.abs(), corr.abs(), (ref*corr.conj()).real, (ref*corr.conj()).imag), dim=1)
        b, c, freq, frames = signals.shape
        weights = self.spectrum(signals.permute(0, 3, 1, 2).reshape(b*frames, c, freq)).tanh()
        weights = weights.reshape(b, frames, 2, freq).permute(0, 2, 3, 1).float()
        change = weights[:, 0] * ref + weights[:, 1] * corr
        temporal = torch.istft(change, horizon, hop_length=64, window=window, onesided=False,
                               length=reference.shape[-1], return_complex=True)
        return x + self.mix(iq(temporal))


class ConditionedPrior(nn.Module):
    def __init__(self, method, width, depth):
        super().__init__()
        self.stem = nn.Conv1d(FEATURES + 2, width, 9, padding=4)
        self.pre = nn.ModuleList(TemporalBlock(width, 2**(i % 5)) for i in range(depth))
        self.context = LongContext(width) if method == 'attention' else None
        self.spectral = TimeFrequencyContext(width) if method == 'time_frequency' else None
        self.time = nn.Sequential(nn.Linear(1, width), nn.SiLU(), nn.Linear(width, width))
        self.head = nn.Conv1d(width, 2, 5, padding=2)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, condition, state, time):
        x = self.stem(torch.cat((condition, iq(state)), dim=1)) + self.time(time[:, None])[:, :, None]
        middle = len(self.pre)//2
        for i, block in enumerate(self.pre):
            x = block(x)
            if i == middle and self.context is not None:
                x = self.context(x)
            if i == middle and self.spectral is not None:
                x = self.spectral(x, complex_wave(condition[:, :2]), complex_wave(condition[:, 2:4]))
        return complex_wave(self.head(F.silu(x)))


class SharedIQRecovery(nn.Module):
    def __init__(self, method, width=48, depth=8, stages=3):
        super().__init__()
        if method not in METHODS or width % 8 or depth < 2 or stages < 1:
            raise ValueError('Invalid recovery method or width/depth/stages')
        self.method, self.stages = method, stages
        self.prior = ConditionedPrior(method, width, depth)
        if self.method == 'unrolled':
            self.consistency = nn.Parameter(torch.full((stages,), -2.))

    def observation(self, y, suggestion, taps, state, evidence):
        level = y.abs().square().mean(-1, keepdim=True).clamp_min(1e-12).sqrt()
        y, suggestion = y / level, suggestion / level
        index = fir_indices(y.shape[-1], taps.shape[-1]//2, y.device)
        basic = y + suggestion
        projection = adjoint(y - receive(basic, taps, index), taps, index)
        # State stores absolute scalar noise and calibrated bounds. Normalize
        # them with the same packet gain as the IQ channels.
        noise = ((state[:, :3] / level.square()).clamp_min(1e-10).log() / 8.).clamp(-3., 2.)
        condition = torch.cat((iq(y), iq(suggestion), iq(projection),
                               noise[:, :, None].expand(-1, -1, y.shape[-1]), evidence), dim=1)
        return condition, basic, y, index, level

    def forward(self, y, suggestion, taps, state, evidence):
        condition, basic, normalized, index, level = self.observation(y, suggestion, taps, state, evidence)
        time = torch.zeros(len(y), device=y.device)
        if self.method == 'unrolled':
            current = basic
            # A bounded soft data update leaves room for an uncertain action.
            action_norm = taps.abs().sum(-1, keepdim=True).square().clamp_min(1.)
            for stage in range(self.stages):
                proposal = current + self.prior(condition, current, time + stage / self.stages)
                gradient = adjoint(normalized - receive(proposal, taps, index), taps, index)
                current = proposal + self.consistency[stage].sigmoid() * gradient / action_norm
        elif self.method == 'flow':
            current = basic
            for step in range(self.stages):
                current = current + self.prior(condition, current, time + step / self.stages) / self.stages
        else:
            current = basic + self.prior(condition, basic, time)
        return torch.where(state[:, 3:4].bool(), current * level, y)

    def flow_training(self, y, suggestion, taps, state, evidence, clean, time):
        condition, basic, _, _, level = self.observation(y, suggestion, taps, state, evidence)
        displacement = clean / level - basic
        point = basic + time[:, None] * displacement
        velocity = self.prior(condition, point, time)
        return (velocity - displacement).abs().square().mean(-1)
