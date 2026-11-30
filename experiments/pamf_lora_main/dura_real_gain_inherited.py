"""Source-initialized physical restoration with identity-initialized real mixing."""
import torch
from torch import nn

from experiments.pamf_lora_main.dura_real_gain_frequency_mix import FrequencyMix
from experiments.pamf_lora_main.dura_real_gain_scratch import _trainable_r17
from experiments.pamf_r65_four_route.stage_polyphase import StageDistilled
from experiments.pamf_restoration.models import complex_iq, pair


class IdentityRealMix(FrequencyMix):
    """Real, bounded per-frequency correction, initially exactly the anchor."""

    def forward(self, received, anchor, physical):
        if (received.ndim != 2 or received.shape != anchor.shape or
                received.shape != physical.shape or not received.is_complex()):
            raise ValueError('Matching complex packet batches required')
        y, a, b = (torch.fft.fft(x, norm='ortho') for x in (received, anchor, physical))
        features = torch.stack((y.abs(), a.abs(), b.abs(), (a-b).abs()), 1).log1p()
        gain = .25 * self.net(features).squeeze(1).tanh()
        return anchor + torch.fft.ifft(gain * (b-a), norm='ortho')


class WiSigInheritedFusion(nn.Module):
    """R17-initialized anchor and a fresh DURA-shaped physical branch."""

    def __init__(self, anchor):
        super().__init__()
        self.anchor = anchor
        self.physical = StageDistilled(parent=None)
        self.gain = IdentityRealMix()

    def forward(self, received):
        if received.ndim != 2 or received.shape[-1] != 256 or not received.is_complex():
            raise ValueError('Expected complex WiSig packets of length 256')
        anchor = _trainable_r17(self.anchor, received)
        physical = complex_iq(self.physical(pair(received)))
        return self.gain(received, anchor, physical)
