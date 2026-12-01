"""Accelerated execution of the existing frozen native dual-path model."""

import torch

from experiments.pamf_lora_main.unified_inherited_fusion import route_iq
from experiments.pamf_r46_cuda_graph.graph import GraphCache
from experiments.pamf_restoration.models import complex_iq, pair


def validate_native_iq(x, device=None, shape=None):
    lora = x.dtype == torch.complex64 and x.ndim == 2 and x.shape[1] == 8192
    wisig = x.dtype == torch.float32 and x.ndim == 3 and x.shape[1:] == (2, 256)
    if not (lora or wisig) or not len(x):
        raise ValueError('Expected native complex64 LoRa [B,8192] or float32 WiSig [B,2,256]')
    if device is not None and x.device != device:
        raise ValueError('Captured device differs')
    if shape is not None and tuple(x.shape) != shape:
        raise ValueError('Captured static shape differs')


class NativeRestorationEngine:
    def __init__(self, model, *, routing='raw_protection', graph=True):
        if model.training or any(parameter.requires_grad for parameter in model.parameters()):
            raise ValueError('Only frozen eval restoration can be accelerated')
        if routing not in ('raw_protection', 'winner'):
            raise ValueError('Expected a frozen native routing rule')
        self.model = model
        self.routing = routing
        self.graph = GraphCache(self.run, validator=validate_native_iq) if graph else None

    def run(self, received):
        paired = received.ndim == 3
        raw = complex_iq(received) if paired else received
        branches, valid = self.model.accelerated_branches(raw)
        weights = self.model.gate(branches.features)
        waveform, _ = route_iq(*branches[:3], weights, self.routing)
        valid = valid & torch.isfinite(weights).all() & torch.isfinite(waveform).all()
        return (pair(waveform) if paired else waveform), valid

    @torch.inference_mode()
    def __call__(self, received):
        validate_native_iq(received)
        output, valid = self.graph(received) if self.graph is not None else self.run(received)
        if not bool(valid):
            raise FloatingPointError('Nonfinite native IQ/action/solver state or nonpositive variance')
        return output

    def setup(self):
        return self.graph.setup() if self.graph is not None else []
