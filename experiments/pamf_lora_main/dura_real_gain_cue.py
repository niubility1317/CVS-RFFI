"""Real gains for the in-phase and quadrature DURA corrections."""

import torch
from torch import nn
from torch.nn import functional as F


PACKET_LIMIT = .20


class PhaseResolvedRealGain(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv1d(5, 24, 3, padding=1, padding_mode='circular'),
                                 nn.SiLU(), nn.Conv1d(24, 2, 3, padding=1, padding_mode='circular'))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, anchor, observed, physical):
        if anchor.shape != observed.shape or observed.shape != physical.shape or observed.ndim != 2:
            raise ValueError('Matching complex packet matrices required')
        blocks = (x.unflatten(-1,(8,-1)) for x in (anchor, observed, physical-anchor))
        base, received, residual = (torch.fft.fft(x,norm='ortho') for x in blocks)
        power = torch.stack(tuple(x.abs().square() for x in (base,received,residual)),dim=2)
        scale = power[:,:,1].mean((1,2),keepdim=True).clamp_min(1e-8)
        base_power = power[:,:,0]
        product = residual * base.conj()
        parallel = base * (product.real / base_power.clamp_min(1e-12))
        quadrature = residual - parallel
        relation = product / (base_power + .002 * scale)
        features = torch.cat(((power/scale[:,:,None]).log1p(),
                              relation.real.tanh().unsqueeze(2),relation.imag.tanh().unsqueeze(2)),dim=2)
        mapped = self.net(F.adaptive_avg_pool1d(features.flatten(0,1),24))
        gains = .5 * F.interpolate(mapped,size=base.shape[-1],mode='linear',align_corners=False).tanh()
        gains = gains.unflatten(0,base.shape[:2])
        edit = torch.fft.ifft(gains[:,:,0]*parallel + gains[:,:,1]*quadrature,norm='ortho').flatten(1)
        budget = PACKET_LIMIT * torch.linalg.vector_norm(anchor,dim=-1,keepdim=True)
        norm = torch.linalg.vector_norm(edit,dim=-1,keepdim=True)
        strength = (norm / budget.clamp_min(1e-12)).clamp(max=1.)
        wave = anchor + edit * (budget / norm.clamp_min(1e-12)).clamp(max=1.)
        return wave, torch.where((wave!=anchor).any(-1),strength.flatten(),0.)


def local_nonlinear_features(wave):
    """Describe local linear, cubic-memory and improper-IQ signal structure."""
    z = wave.unflatten(-1,(8,-1))
    energy = z.abs().square().mean(-1,keepdim=True).clamp_min(1e-8)
    scaled = z / energy.sqrt()
    cubic = (scaled.abs().square()-1.) * scaled
    cubic = cubic / cubic.abs().square().mean(-1,keepdim=True).add(1e-6).sqrt()
    entries = [(energy / energy.mean(1,keepdim=True)).log().squeeze(-1).tanh(),
               scaled.square().mean(-1).abs()]
    for lag in (1,2,4):
        previous = scaled[...,:-lag].conj()
        linear = (scaled[...,lag:] * previous).mean(-1)
        memory = (cubic[...,lag:] * previous).mean(-1)
        entries.extend((linear.real,linear.imag,memory.real,memory.imag))
    return torch.stack(entries,dim=-1)
