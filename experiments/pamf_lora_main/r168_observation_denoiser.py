"""Source-trainable, bounded observation edits and separate remaining-noise power."""

import torch
from torch import nn
from torch.nn import functional as F

from .r168_shared_trainable import energy


def scale_iq(y):
    return energy(y).clamp_min(1e-12).sqrt()


def tone_candidates(y):
    """Fit two spectral peaks and expose agreement on disjoint time windows."""
    length = y.size(-1)
    scale = scale_iq(y)
    x = y / scale
    taper = torch.hann_window(length, device=y.device)
    power = torch.fft.fft(x * taper).abs().square().clamp_min(1e-8)
    background = F.avg_pool1d(F.pad(power[:, None], (8, 8), mode="circular"), 17, stride=1)[:, 0]
    contrast = (power / background.clamp_min(1e-8)).clamp_min(1e-6)
    first = contrast.argmax(-1, keepdim=True)
    index = torch.arange(length, device=y.device)
    distance = (index - first).abs()
    second = contrast.masked_fill(distance.minimum(length-distance) <= 3, -1.).argmax(-1, keepdim=True)
    peaks = torch.cat((first, second), -1)
    log_power = power.log()
    left = log_power.gather(1, (peaks - 1).remainder(length))
    mid = log_power.gather(1, peaks)
    right = log_power.gather(1, (peaks + 1).remainder(length))
    curvature = (left - 2*mid + right).clamp_max(-1e-3)
    frac = (.5 * (left-right) / curvature).clamp(-.5,.5)
    frequency = (peaks + frac + length/2).remainder(length)/length-.5
    angles = 2*torch.pi*frequency[..., None]*index
    carrier = torch.polar(torch.ones_like(angles), angles)
    demodulated = x[:, None, :] * carrier.conj()
    result = []
    for width in (32, 128):
        windows = demodulated.unflatten(-1, (-1, width)).mean(-1)
        odd, even = windows[..., 1::2].mean(-1), windows[..., ::2].mean(-1)
        result.append((odd.conj()*even).real / (odd.abs()*even.abs()).clamp_min(1e-6))
        agreement = windows.mean(-1).abs().square()/energy(windows).squeeze(-1).clamp_min(1e-7)
        result.append(agreement.clamp(0,1))
    coefficient = demodulated.mean(-1)
    features = torch.stack((*result, contrast.gather(1, peaks).log(), coefficient.abs(),
                            frequency.abs(), frac.abs()), -1)
    return scale[:, None]*coefficient[..., None]*carrier, features


def pulse_candidates(y):
    """Predict a short impulse direction from neighbors that exclude the center."""
    scale = scale_iq(y)
    x = y / scale
    pad = torch.cat((x[:, :1].expand(-1, 2), x, x[:, -1:].expand(-1, 2)), -1)
    left, right, far_left, far_right = pad[:, 1:-3], pad[:, 3:-1], pad[:, :-4], pad[:, 4:]
    expected = .35*(left + right) + .15*(far_left+far_right)
    residue = x - expected
    neighbor = (.25*(left.abs().square()+right.abs().square()+
                     far_left.abs().square()+far_right.abs().square())).sqrt().clamp_min(.05)
    estimate = (left.conj()*right).real/(left.abs()*right.abs()).clamp_min(.01)
    feats = torch.stack((x.abs(), residue.abs(), neighbor, x.abs()/neighbor,
                         expected.abs(), estimate), 1).clamp(-12, 12)
    interior = torch.arange(x.size(-1),device=x.device)
    valid = (interior >= 2) & (interior < x.size(-1)-2)
    return residue*scale*valid, feats


def ideal_dose(candidate, target, reduce_dims=()):
    numerator = (candidate.conj()*target).real
    power = candidate.abs().square()
    if reduce_dims:
        numerator, power = numerator.sum(reduce_dims), power.sum(reduce_dims)
    return (numerator/power.clamp_min(1e-8)).clamp(0.,1.)


def cap_edit(direction, y, cap):
    norm = energy(direction).clamp_min(1e-12).sqrt()
    return direction * (cap*scale_iq(y)/norm).clamp(max=1.)


def apply_tone(y, candidates, dose, threshold):
    on = dose > threshold
    direction = (candidates*(dose*on)[..., None]).sum(1)
    return cap_edit(direction,y,.65), on.any(-1)


def apply_pulse(y, candidate, dose, threshold):
    valid = (dose > threshold) & (candidate.abs() > 0.)
    direction = candidate * dose * valid
    return cap_edit(direction,y,.6), valid.any(-1)


class ObservationHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.tone_head = nn.Sequential(nn.Linear(8, 24), nn.SiLU(), nn.Linear(24,1))
        self.pulse_head = nn.Sequential(nn.Conv1d(6,16,7,padding=3), nn.SiLU(),
                                        nn.Conv1d(16,16,5,padding=4,dilation=2), nn.SiLU(),
                                        nn.Conv1d(16,1,1))
        self.power_head = nn.Sequential(nn.Linear(13,32), nn.SiLU(), nn.Linear(32,1))
        for final in (self.tone_head[-1], self.pulse_head[-1]):
            nn.init.constant_(final.bias, -2.)

    def tone(self, y):
        candidate, features = tone_candidates(y)
        return candidate, self.tone_head(features)[...,0].sigmoid()

    def pulse(self, y):
        candidate, features = pulse_candidates(y)
        return candidate, self.pulse_head(features)[:,0].sigmoid()

    def power(self, y, edit):
        z = y-edit
        scale = scale_iq(y)
        x = z/scale
        lagged = []
        for lag in (1,4,16,20,64,128):
            corr = (x[:, lag:]*x[:, :-lag].conj()).mean(-1,keepdim=True)
            lagged.append(corr.abs())
        powers = torch.fft.fft(x, norm="ortho").abs().square()
        bands = powers.unflatten(-1,(4,-1)).mean(-1).log1p()
        stats = torch.cat((*lagged, bands, scale.log().clamp(-10,10),
                           energy(edit/scale), x.abs().square().std(-1,keepdim=True)), -1)
        relative_log = self.power_head(stats).clamp(-14.,0.)
        return relative_log.exp()*scale.square(), relative_log
