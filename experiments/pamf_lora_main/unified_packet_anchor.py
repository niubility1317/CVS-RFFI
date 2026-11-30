"""Learn a native IQ anchor from full-packet spectra and shared segment context."""

import math
from typing import NamedTuple

import torch
from torch import nn

from experiments.pamf_lora_main.unified_replica_coherence_model import receive_phase
from experiments.pamf_reception_restore.models import Core, mirror_spectrum
from experiments.pamf_restoration.models import complex_iq, pair


SEGMENTS = 8
CONTEXT = 24


class AnchorInput(NamedTuple):
    received: torch.Tensor
    normalized: torch.Tensor
    scale: torch.Tensor
    frame: torch.Tensor


class UnifiedPacketAnchor(nn.Module):
    """One recovery graph on either reference's native length and tensor layout."""

    def __init__(self):
        super().__init__()
        self.spectral = Core(incoming=4, outgoing=4, widths=(16, 32, 48))
        self.segment_summary = nn.Linear(16, CONTEXT)
        self.segment_position = nn.Parameter(torch.zeros(SEGMENTS, CONTEXT))
        self.context = nn.MultiheadAttention(CONTEXT, num_heads=4, batch_first=True)
        self.norm = nn.LayerNorm(CONTEXT)
        self.edit = Core(incoming=8 + CONTEXT, outgoing=4, widths=(24, 40, 56))

    @staticmethod
    def prepare(received):
        scale = received.abs().square().mean(-1, keepdim=True).clamp_min(1.e-12).sqrt()
        with torch.no_grad():
            frame, _ = receive_phase(received)
        return AnchorInput(received, received / scale, scale, frame)

    def restore(self, basis):
        raw, observed, scale, frame = basis
        spectrum = torch.fft.fft(observed, norm='ortho')
        image = mirror_spectrum(spectrum)
        params = self.spectral(torch.cat((pair(spectrum), pair(image)), dim=1))
        main = torch.polar((math.log(4) * params[:, 0].tanh()).exp(), math.pi * params[:, 1].tanh())
        conjugate = .25 * torch.complex(params[:, 2].tanh(), params[:, 3].tanh())
        proposal = torch.fft.ifft(main * spectrum + conjugate * image, norm='ortho')

        features = torch.cat(tuple(pair(x) for x in (observed, proposal, observed * frame.conj(),
                                                    proposal * frame.conj())), dim=1)
        blocks = features.unflatten(-1, (SEGMENTS, -1)).transpose(1, 2)
        magnitudes = blocks.square().mean(-1).clamp_min(1.e-8).sqrt()
        tokens = self.segment_summary(torch.cat((blocks.mean(-1), magnitudes), dim=-1)) + self.segment_position
        context = self.context(tokens, tokens, tokens, need_weights=False)[0]
        context = self.norm(tokens + context).unsqueeze(-1).expand(-1, -1, -1, blocks.shape[-1])
        outputs = self.edit(torch.cat((blocks, context), dim=2).flatten(0, 1))
        native, rotated = (complex_iq(v).reshape_as(observed) for v in outputs.split(2, dim=1))
        restored = raw + scale * (native + rotated * frame)
        return restored, raw + scale * (proposal - observed)

    def forward(self, received, *, return_spectral=False):
        paired = received.ndim == 3
        if paired:
            if received.shape[1:] != (2, 256) or received.dtype != torch.float32:
                raise ValueError('Expected WiSig reference I/Q in float32 [B,2,256]')
            received = complex_iq(received)
        if (received.ndim != 2 or received.shape[-1] not in (256, 8192)
                or received.dtype != torch.complex64 or not len(received)):
            raise ValueError('Expected the registered native complex64 sample grid')
        restored, proposal = self.restore(self.prepare(received))
        if paired:
            restored, proposal = pair(restored), pair(proposal)
        return (restored, proposal) if return_spectral else restored
