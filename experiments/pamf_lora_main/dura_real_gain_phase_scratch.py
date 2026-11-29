"""Fresh phase-preserving counterparts of the two dataset fusion graphs."""
from contextlib import contextmanager

import torch

from experiments.pamf_lora_main.dura_real_gain_phase_rank import PhaseRankGain
from experiments.pamf_lora_main.dura_real_gain_scratch import (
    LoRaScratchFusion, WiSigScratchFusion, _trainable_r17,
)
from experiments.pamf_restoration.models import complex_iq, pair


class PhaseScratchGain(PhaseRankGain):
    """Positive real spectral gain around a freshly trained anchor."""
    def forward(self, received, anchor, physical):
        if (received.ndim != 2 or received.shape != anchor.shape or
                received.shape != physical.shape or received.shape[-1] not in (256, 8192) or
                not all(tensor.is_complex() for tensor in (received, anchor, physical))):
            raise ValueError('Expected matching complex registered packet shapes')
        return super().forward(received, anchor, physical)


class LoRaPhaseScratchFusion(LoRaScratchFusion):
    def __init__(self, anchor):
        super().__init__(anchor)
        self.gain = PhaseScratchGain()

    def forward(self, received):
        if received.ndim != 2 or received.shape[-1] != 8192 or not received.is_complex():
            raise ValueError('Expected complex native LoRa packets of length 8192')
        return self.gain(received, self.anchor(received), self.r17(received))[0]


class WiSigPhaseScratchFusion(WiSigScratchFusion):
    def __init__(self):
        super().__init__()
        self.gain = PhaseScratchGain()

    def forward(self, received):
        if received.ndim != 2 or received.shape[-1] != 256 or not received.is_complex():
            raise ValueError('Expected complex WiSig packets of length 256')
        anchor = complex_iq(self.dura(pair(received)))
        physical = _trainable_r17(self.r17, received)
        return self.gain(received, anchor, physical)[0]


@contextmanager
def phase_models():
    """Scope dataset variants to a reused entry point and restore them afterward."""
    from experiments.pamf_lora_main import dura_real_gain_scratch as scratch
    previous = scratch.LoRaScratchFusion, scratch.WiSigScratchFusion
    try:
        scratch.LoRaScratchFusion = LoRaPhaseScratchFusion
        scratch.WiSigScratchFusion = WiSigPhaseScratchFusion
        yield
    finally:
        scratch.LoRaScratchFusion, scratch.WiSigScratchFusion = previous
