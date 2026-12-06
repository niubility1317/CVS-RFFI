"""Residual-constrained prior trained on the registered WiSig B1 continuation."""

import math

import torch

from .observation_gain import rms
from .receive_waveform_branch_train import fork, with_precision
from .shared_iq_restorer import apply_precision, channels, unpack
from .shared_receive_waveform import SharedReceiveWaveform


class ConstrainedPriorRestorer(SharedReceiveWaveform):
    """Use the same CNN to scale the weighted adjoint residual by a bounded complex gain."""

    def __init__(self):
        super().__init__("one_way")

    def prior_proposal(self, observed, signal, waveform, action, projected, precision):
        backprojection = action.adjoint(apply_precision(signal - projected, precision))
        features = torch.cat(tuple(channels(z) for z in (observed, signal, waveform, backprojection)), 1)
        multiplier = unpack(self.prior(features).tanh()) / math.sqrt(2.)
        return waveform + multiplier * backprojection

    def forward(self, iq):
        if iq.ndim != 2 or not iq.is_complex() or iq.shape[-1] not in (256, 8192):
            raise ValueError("Expected one or more current complex IQ packets of native length")
        scale = rms(iq)
        observed = iq / scale
        state = with_precision(self.observation(observed), "frozen")
        return self.stages(observed, state)[-1].waveform * scale


def fit(data, alternate, microbatch, pretrain_root, output, *, device="cuda"):
    """Restore B's matched frozen-front optimizer, samples and total update budget."""
    return fork("frozen", data, alternate, microbatch, pretrain_root, output,
                device=device, model_factory=ConstrainedPriorRestorer)
