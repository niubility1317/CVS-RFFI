"""DURA-anchored positive real spectral gain with R17-observable features."""
import torch

from experiments.pamf_lora_main.dura_real_gain_frequency_mix import FrequencyMix


class PhaseRankGain(FrequencyMix):
    def forward(self, received, dura, r17):
        y, a, b = (torch.fft.fft(x, norm='ortho') for x in (received, dura, r17))
        features = torch.stack((y.abs(), a.abs(), b.abs(), (a-b).abs()), dim=1).log1p()
        gain = 1. + .25 * self.net(features).squeeze(1).tanh()
        return torch.fft.ifft(gain*a, norm='ortho'), gain
