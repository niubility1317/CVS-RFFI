"""Source-trained packet-local reliability for common recovery branches."""
import math
import torch
from torch import nn
from torch.nn import functional as F


def choices(received, r17, real):
    if received.ndim != 2 or not received.is_complex() or r17.shape != received.shape or real.shape != received.shape:
        raise ValueError('Matching complex current-packet signals required')
    cross = (r17.conj() * real).sum(-1, keepdim=True)
    phase = torch.where(cross.abs() > 1e-12, cross / cross.abs().clamp_min(1e-12), torch.ones_like(cross))
    fused = .5 * (real + r17 * phase)
    return received, r17, real, fused


def features(logits):
    if logits.ndim != 3 or logits.shape[1] != 4 or logits.shape[2] < 2 or not torch.isfinite(logits).all():
        raise ValueError('Finite four-branch default-head logits required')
    p = logits.softmax(-1)
    top = p.topk(2, dim=-1).values
    entropy = -(p * p.clamp_min(1e-12).log()).sum(-1) / math.log(p.shape[-1])
    labels = logits.argmax(-1)
    agreement = (labels[:, :, None] == labels[:, None, :]).float().mean(-1)
    identity = torch.eye(4, dtype=logits.dtype, device=logits.device).expand(len(logits), -1, -1)
    return torch.cat((top[..., :1], (top[..., 0]-top[..., 1])[..., None], entropy[..., None], agreement[..., None], identity), -1)


def pseudo_targets(clean_logits, logits):
    if clean_logits.ndim != 2 or logits.ndim != 3 or logits.shape[0] != clean_logits.shape[0] or logits.shape[2] != clean_logits.shape[1]:
        raise ValueError('Matching clean and branch teacher logits required')
    p = clean_logits.softmax(-1)
    return logits.argmax(-1) == p.argmax(-1)[:, None], p.max(-1).values >= .95


def pairwise_loss(scores, targets, accepted):
    if scores.ndim != 2 or targets.shape != scores.shape or accepted.shape != scores.shape[:1]:
        raise ValueError('Matching scores, correctness and acceptance required')
    mask = targets[:, :, None] & ~targets[:, None, :] & accepted[:, None, None]
    margins = scores[:, :, None] - scores[:, None, :]
    return (F.softplus(-margins) * mask).sum() / mask.sum().clamp_min(1)


def physical_features(signals):
    if len(signals) != 4 or any(x.shape != signals[0].shape or not x.is_complex() for x in signals):
        raise ValueError('Four matching current-packet complex signals required')
    z = signals[0]
    power = z.abs().square().mean(-1).clamp_min(1e-12)
    spectrum = torch.fft.fft(z, norm='ortho').abs() / power.sqrt()[:, None]
    rows = []
    for value in signals:
        other_power = value.abs().square().mean(-1).clamp_min(1e-12)
        ratio = (other_power / power).log()
        distortion = ((value-z).abs().square().mean(-1)/power).log1p()
        coherence = (value.conj()*z).mean(-1).abs() / (other_power*power).sqrt()
        other_spectrum = torch.fft.fft(value, norm='ortho').abs() / other_power.sqrt()[:, None]
        spectral_difference = (other_spectrum-spectrum).abs().mean(-1)
        rows.append(torch.stack((ratio, distortion, coherence, spectral_difference), -1))
    return torch.stack(rows, 1)


def spectral_features(signals):
    if len(signals) != 4 or signals[0].ndim != 2 or any(x.shape != signals[0].shape or not x.is_complex() for x in signals):
        raise ValueError('Four matching current-packet complex signals required')
    y = torch.fft.fft(signals[0], norm='ortho')
    power = y.abs().square().mean(-1, keepdim=True).clamp_min(1e-12)
    rows = []
    for value in signals:
        branch = torch.fft.fft(value, norm='ortho')
        cross = y.conj() * branch / power
        sample = torch.stack(((y.abs().square()/power).log1p(), (branch.abs().square()/power).log1p(),
                              cross.real.tanh(), cross.imag.tanh()), 1)
        rows.append(F.adaptive_avg_pool1d(sample, 256))
    return torch.stack(rows, 1)


class Reliability(nn.Module):
    def __init__(self, input_features=8):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(input_features, 32), nn.SiLU(), nn.Linear(32, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


class SpectrumReliability(nn.Module):
    def __init__(self):
        super().__init__()
        self.spectral = nn.Sequential(nn.Conv1d(4, 32, 7, stride=2, padding=3), nn.SiLU(),
            nn.Conv1d(32, 64, 5, stride=2, padding=2), nn.SiLU(),
            nn.Conv1d(64, 64, 3, stride=2, padding=1), nn.SiLU(), nn.AdaptiveAvgPool1d(1))
        self.net = nn.Sequential(nn.Linear(76, 64), nn.SiLU(), nn.Linear(64, 1))

    def forward(self, x, spectra):
        batch, routes = x.shape[:2]
        encoded = self.spectral(spectra.reshape(batch*routes, 4, 256)).reshape(batch, routes, 64)
        return self.net(torch.cat((x, encoded), -1)).squeeze(-1)


def choose(signals, scores):
    if len(signals) != 4 or scores.shape != (len(signals[0]), 4):
        raise ValueError('Four signals and matching reliability scores required')
    return torch.stack(signals, 1)[torch.arange(len(scores), device=scores.device), scores.argmax(1)]
