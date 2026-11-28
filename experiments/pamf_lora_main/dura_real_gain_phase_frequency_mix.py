"""Packet-observable real spectral mixture using relative phase features."""

import torch
from torch import nn


class PhaseFrequencyMix(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Conv1d(8,32,5,padding=2),nn.GELU(),
                               nn.Conv1d(32,32,5,padding=2),nn.GELU(),nn.Conv1d(32,1,1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, received, dura, r17):
        y,a,b=(torch.fft.fft(x,norm='ortho') for x in (received,dura,r17))
        ab=a*b.conj()/(a.abs()*b.abs()+1e-6)
        ya=y*a.conj()/(y.abs()*a.abs()+1e-6)
        amplitudes=torch.stack((y.abs(),a.abs(),b.abs(),(a-b).abs()),dim=1).log1p()
        features=torch.cat((amplitudes,ab.real[:,None],ab.imag[:,None],ya.real[:,None],ya.imag[:,None]),dim=1)
        weight=self.net(features).squeeze(1).sigmoid()
        return torch.fft.ifft(weight*a+(1-weight)*b,norm='ortho'),weight
