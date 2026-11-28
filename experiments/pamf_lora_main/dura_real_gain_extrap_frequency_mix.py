"""Real spectral mixture allowing bounded extrapolation of fixed restorers."""

import torch
from experiments.pamf_lora_main.dura_real_gain_frequency_mix import FrequencyMix


class ExtrapFrequencyMix(FrequencyMix):
    def forward(self,received,dura,r17):
        y,a,b=(torch.fft.fft(x,norm='ortho') for x in (received,dura,r17))
        features=torch.stack((y.abs(),a.abs(),b.abs(),(a-b).abs()),dim=1).log1p()
        weight=.5+1.5*torch.tanh(self.net(features).squeeze(1))
        return torch.fft.ifft(weight*a+(1-weight)*b,norm='ortho'),weight
