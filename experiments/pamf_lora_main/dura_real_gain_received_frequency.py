"""Bounded real-frequency received-minus-DURA correction."""

import torch
from experiments.pamf_lora_main.dura_real_gain_frequency_mix import FrequencyMix


class ReceivedFrequencyGain(FrequencyMix):
    def forward(self,received,dura,r17):
        y,a,b=(torch.fft.fft(x,norm='ortho') for x in (received,dura,r17))
        features=torch.stack((y.abs(),a.abs(),b.abs(),(y-a).abs()),dim=1).log1p()
        gain=.5*torch.tanh(self.net(features).squeeze(1))
        return torch.fft.ifft(a+gain*(y-a),norm='ortho'),gain
