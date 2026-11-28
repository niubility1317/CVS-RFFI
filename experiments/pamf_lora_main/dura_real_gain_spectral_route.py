"""Channel-aware current-packet routing with coarse spectral features."""
import torch
from torch import nn
from torch.nn import functional as F
from experiments.pamf_lora_main.dura_real_gain_trio_gate import trio_features


def spectral_route_features(logits, waves):
    if len(waves)!=3 or any(z.ndim!=2 or not z.is_complex() or z.shape[-1]!=8192 for z in waves):
        raise ValueError('Expected three complex 8192-point packet waves')
    spectra=[torch.fft.fft(z,dim=-1,norm='ortho') for z in waves]
    def bands(z):
        return F.adaptive_avg_pool1d(z.unsqueeze(1),16).squeeze(1)
    reference=bands(spectra[0].abs().square())
    mean=reference.mean(-1,keepdim=True).clamp_min(1e-8)
    original=torch.log1p(reference/mean)
    residuals=[torch.log1p(bands((z-spectra[0]).abs().square())/(reference+1e-5*mean)) for z in spectra[1:]]
    result=torch.cat((trio_features(logits,waves),original,*residuals),dim=-1)
    if result.shape[-1]!=80:
        raise ValueError('Expected 80 per-packet route features')
    return result


class SpectralRouteGate(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(80,128),nn.GELU(),nn.Linear(128,64),nn.GELU(),nn.Linear(64,3))

    def forward(self,features):
        return self.net(features)
