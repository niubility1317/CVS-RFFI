"""Source-trained packet-local reliability for common recovery branches."""
import math
import torch
from torch import nn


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


class Reliability(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(8, 32), nn.SiLU(), nn.Linear(32, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def choose(signals, scores):
    if len(signals) != 4 or scores.shape != (len(signals[0]), 4):
        raise ValueError('Four signals and matching reliability scores required')
    return torch.stack(signals, 1)[torch.arange(len(scores), device=scores.device), scores.argmax(1)]
