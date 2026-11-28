"""Packet-global real spectral mixture with bounded extrapolation."""

import torch
from experiments.pamf_lora_main.dura_real_gain_global_frequency import GlobalFrequencyMix


class GlobalExtrapMix(GlobalFrequencyMix):
    def forward(self, received, dura, r17):
        y, a, b = (torch.fft.fft(x, norm='ortho') for x in (received, dura, r17))
        rel = a.conj()*b / (a.abs()*b.abs() + 1e-8)
        features = torch.stack((y.abs().log1p(), a.abs().log1p(), b.abs().log1p(),
                                (a-b).abs().log1p(), rel.real, rel.imag), dim=1)
        local = self.local(features)
        global_context = local.mean(-1, keepdim=True).expand_as(local)
        probability = self.net(torch.cat((local, global_context), dim=1)).squeeze(1).sigmoid()
        weight = 3*probability - 1
        return torch.fft.ifft(weight*a + (1-weight)*b, norm='ortho'), probability
