"""Identity-initialized timing and main-path neural operators for native IQ."""

import torch
from torch import nn
from torch.nn import functional as F

from .r168_shared_trainable import ReceiveAction, energy, solve


class ResidualBlock(nn.Module):
    def __init__(self, dilation):
        super().__init__()
        self.filter = nn.Conv1d(32, 32, 7, padding=3*dilation, dilation=dilation, groups=32)
        self.mix = nn.Conv1d(32, 32, 1)

    def forward(self, x):
        return x + .3 * self.mix(F.silu(self.filter(x)))


def direct_action(timing, drift, phase, slope, loggain, length, reflect):
    u = torch.linspace(-1, 1, length, device=timing.device)
    shift = timing[:, None, None] + drift[:, None, None] * u
    angle = phase[:, None] + slope[:, None] * u
    direct = torch.polar(loggain[:, None].exp().expand_as(angle), angle)[:, None]
    zero = torch.zeros_like(direct)
    edge = timing.new_full((len(timing),1), float(reflect))
    return ReceiveAction.compile(shift, direct, zero, zero[:, 0, :1], edge)


class BranchModel(nn.Module):
    def __init__(self, reflect):
        super().__init__()
        self.reflect = reflect
        self.stem = nn.Conv1d(3, 32, 9, padding=4)
        self.blocks = nn.Sequential(ResidualBlock(1), ResidualBlock(4))
        self.delay_score = nn.Sequential(nn.Conv1d(96, 24, 5, padding=2), nn.SiLU(), nn.Conv1d(24, 1, 1))
        self.clock = nn.Sequential(nn.Linear(33, 24), nn.SiLU(), nn.Linear(24, 2))
        self.phase = nn.Sequential(nn.Linear(52, 32), nn.SiLU(), nn.Linear(32, 2))
        self.gain = nn.Sequential(nn.Linear(52, 16), nn.SiLU(), nn.Linear(16, 1))
        self.register_buffer("lags", torch.arange(-16, 49))
        for head in (self.delay_score[-1], self.clock[-1], self.phase[-1], self.gain[-1]):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def controls(self, y):
        n = y.shape[-1]
        scale = energy(y).clamp_min(1e-12).sqrt()
        x = y / scale
        feature = self.blocks(F.silu(self.stem(torch.stack((x.real, x.imag, x.abs()), 1))))
        windows = F.avg_pool1d(feature, 256, stride=128)
        if n > 256:
            drift_feature = windows[:, :, -1] - windows[:, :, 0]
        else:
            drift_feature = feature[:, :, n//2:].mean(-1) - feature[:, :, :n//2].mean(-1)
        lags = self.lags
        anchors = y.real.new_tensor((.125, .25, .5)) * n
        points = (anchors.long()[:, None] + lags).clamp(0,n-1).flatten()
        candidate = feature.index_select(-1, points).reshape(len(y), 96, len(lags))
        logits = self.delay_score(candidate)[:, 0] - .015 * lags.abs()
        peak = logits.argmax(-1)
        prob = logits.softmax(-1)
        hard = F.one_hot(peak, len(lags)).to(prob)
        coarse = ((hard + prob - prob.detach()) * lags).sum(-1)
        fine, drift = self.clock(torch.cat((drift_feature, prob.max(-1, keepdim=True).values), dim=-1)).unbind(-1)
        lag_list = (1, 4, 16, 20, 64, 128, n//4, n//2, n//8)
        corr = torch.stack([(x[:, k:] * x[:, :-k].conj()).mean(-1) for k in lag_list], -1)
        stats = torch.cat((windows.mean(-1), corr.real, corr.imag, scale.log().clamp(-8,8),
                           x.abs().square().std(dim=-1,keepdim=True)), -1)
        phase, slope = self.phase(stats).unbind(-1)
        loggain = self.gain(stats)[:, 0]
        params = (coarse + .5*fine.tanh(), 2.*drift.tanh(), 3.14159265*phase.tanh(),
                  6.2831853*slope.tanh(), .9*loggain.tanh())
        return params, logits, stats

    def action(self, y, params, mode):
        timing, drift, phase, slope, gain = params
        zero = torch.zeros_like(timing)
        if mode == "phase":
            timing, drift = zero, zero
        elif mode == "timing":
            phase, slope, gain = zero, zero, zero
        elif mode != "joint":
            raise ValueError("Unknown first-stage operator branch")
        return direct_action(timing, drift, phase, slope, gain, y.size(-1), self.reflect)

    def restore(self, y, params, mode, observation=None):
        signal = y if observation is None else observation
        return solve(signal, self.action(y, params, mode), signal.real.new_zeros((len(y),1)))


class Protection(nn.Module):
    def __init__(self):
        super().__init__()
        self.risk = nn.Sequential(nn.Linear(58, 16), nn.SiLU(), nn.Linear(16, 1))

    def forward(self, input_stats, params, original, restored):
        change = (energy(restored-original)/energy(original).clamp_min(1e-6)).sqrt()
        vals = torch.stack(params, -1)
        vals = vals / vals.new_tensor((32.,2.,3.14159265,6.2831853,1.))
        return self.risk(torch.cat((input_stats, vals, change),-1))[:, 0]

    @staticmethod
    def select(y, candidate, score, threshold):
        active = score > threshold
        return torch.where(active[:, None], candidate, y), active
