"""Fresh, fully trainable DURA/real-gain fusion graphs for both data contracts.

No checkpoint is loaded here.  Dataset-specific source training and evaluation
own all data access and checkpoint I/O.
"""
import torch
from torch import nn

from experiments.pamf_action_restore.models import ActionRestorer, SCALE
from experiments.pamf_lora_main.dura_real_gain_frequency_mix import FrequencyMix
from experiments.pamf_lora_main.dura_real_gain_packet2d import PacketR17Gain
from experiments.pamf_lora_main.dura_real_gain_unroll import fused_anchor_unroll
from experiments.pamf_lora_main.w24_native_dura import NativeDura
from experiments.pamf_r65_four_route.stage_polyphase import StageDistilled
from experiments.pamf_reception_restore.models import ComplexTFUNet
from experiments.pamf_restoration.models import complex_iq, pair
from experiments.pamf_uncertainty_restore.models import weighted_map
from experiments.pamf_unrolled_restore.models import UnrolledRestorer


def _trainable_r17(model, received):
    """The original three-stage solver with gradients through R02 and R07."""
    received_pair = pair(received)
    base = model.frozen.coarse(received_pair)
    action, variance = model.frozen.estimator(received_pair, base)
    logvar = (variance.log().clamp(-16, 4) / 8)[:, None, None].expand(-1, 1, 256)
    variance = variance[:, None].expand_as(received.real)
    current = base
    for prior in model.prior:
        innovation = pair(action.adjoint(received - action(complex_iq(current))))
        innovation = innovation / (innovation.square().mean((1, 2), keepdim=True) + 1e-6).sqrt()
        proposal = base + SCALE * prior(torch.cat((received_pair, base, current, innovation, logvar), 1))
        current = pair(weighted_map(action, received, complex_iq(proposal), variance,
                                    steps=2, initial=complex_iq(current)))
    return complex_iq(current)


class WiSigScratchFusion(nn.Module):
    """Two-stage DURA and three-stage R17 mixed by packet real frequency weights."""
    def __init__(self):
        super().__init__()
        self.dura = StageDistilled(parent=None)
        self.r17 = UnrolledRestorer('unroll_unshared', ActionRestorer(ComplexTFUNet()))
        self.r17.requires_grad_(True)
        self.gain = FrequencyMix()
        # This is a fixed initialization, not a threshold fitted to target data.
        nn.init.constant_(self.gain.net[-1].bias, 4.)

    def forward(self, received):
        if received.ndim != 2 or received.shape[-1] != 256 or not received.is_complex():
            raise ValueError('Expected complex WiSig packets of length 256')
        dura = complex_iq(self.dura(pair(received)))
        r17 = _trainable_r17(self.r17, received)
        return self.gain(received, dura, r17)[0]


class LoRaScratchFusion(nn.Module):
    """A newly initialized packet anchor, R02/R07/R17 and real spectral gain."""
    def __init__(self, anchor):
        super().__init__()
        self.anchor = anchor
        self.r17 = NativeDura()
        self.gain = PacketR17Gain(1024)
        # Nonzero initial coupling allows the physical network to receive gradients.
        nn.init.normal_(self.gain.net[-1].weight, mean=0., std=1e-4)
        self.requires_grad_(True)

    def forward(self, received):
        if received.ndim != 2 or received.shape[-1] != 8192 or not received.is_complex():
            raise ValueError('Expected complex native LoRa packets of length 8192')
        anchor = self.anchor(received)
        return fused_anchor_unroll(self.r17, self.gain, received, anchor, train_action=True)
