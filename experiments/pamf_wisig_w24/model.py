"""phase_native24, ported from LoRa commit 26629faed (repair_features, tri_clean95).

Keep the W24 encoder, first-edge convention, time-frequency and phase projections,
native phase residual cap and two-head sum. The task has six WiSig classes.
"""
from contextlib import contextmanager
from types import MethodType

import torch
from torch import nn
from torch.nn import functional as F

from .inputs import ShortTraining


def centered_norm(logits):
    return (logits - logits.mean(1, keepdim=True)).norm(dim=1, keepdim=True)


class W24(nn.Module):
    def __init__(self, arm, response):
        super().__init__()
        self.inputs = ShortTraining(arm, response)
        self.encoder = nn.Sequential(
            nn.Conv1d(3, 24, 9, stride=2, padding=4), nn.GroupNorm(4, 24), nn.SiLU(),
            nn.Conv1d(24, 40, 7, stride=2, padding=3), nn.GroupNorm(5, 40), nn.SiLU(),
            nn.Conv1d(40, 48, 5, stride=2, padding=2), nn.GroupNorm(6, 48), nn.SiLU(),
            nn.AdaptiveAvgPool1d(8), nn.Flatten(), nn.Linear(384, 160), nn.LayerNorm(160), nn.SiLU())
        self.cls_head = nn.Linear(160, 6)
        nn.init.zeros_(self.cls_head.weight)
        nn.init.zeros_(self.cls_head.bias)
        self.time_frequency = nn.Sequential(
            nn.Conv2d(2, 16, 3, padding=1), nn.GroupNorm(4, 16), nn.SiLU(),
            nn.Conv2d(16, 24, 3, padding=1, stride=2), nn.GroupNorm(4, 24), nn.SiLU(),
            nn.AdaptiveAvgPool2d((4, 5)), nn.Flatten(), nn.Linear(480, 160), nn.LayerNorm(160))
        self.edge_features = nn.Sequential(nn.LayerNorm(320), nn.Linear(320, 160), nn.LayerNorm(160))
        self.phase_curvature = nn.Sequential(nn.Linear(12, 32), nn.LayerNorm(32), nn.SiLU(),
                                             nn.Linear(32, 160), nn.LayerNorm(160))
        self.native_boundary = nn.Sequential(nn.LayerNorm(389), nn.Linear(389, 96), nn.SiLU(),
                                             nn.Linear(96, 160, bias=False))
        nn.init.zeros_(self.native_boundary[-1].weight)

    def forward(self, x, raw_logits):
        traces, spectrum, phase, native = self.inputs(x)
        h = self.encoder(traces.flatten(0, 1)).reshape(len(x), 8, 160)
        first = h[:, 0] - h[:, 1:-1].mean(1)
        edges = torch.cat((first, torch.zeros_like(first)), 1)
        aligned = h.mean(1) + .10 * self.edge_features(edges)
        aligned = aligned + .10 * self.time_frequency(spectrum)
        aligned = aligned + .10 * self.phase_curvature(phase)
        residual = .25 * self.native_boundary(native)
        core = raw_logits + F.linear(aligned, self.cls_head.weight, self.cls_head.bias)
        delta = F.linear(residual, self.cls_head.weight)
        scale = (.35 * centered_norm(core.detach()) / centered_norm(delta).clamp_min(1e-8)).clamp(max=1.)
        return aligned + residual * scale


def joint(raw, extra):
    # Native forward and joint contrast consume a 160-vector. Keep the two
    # matching readouts on this specific tensor, never in a module-level cache.
    h = raw + .10 * extra
    h.w24_pair = (raw, extra)
    return h


def features(self, x):
    from experiments.cvs_feature_sequence50.features import SequenceReference
    raw = SequenceReference.features(self, x)
    logits = self.core.id_backbone.cls_head.classify(raw)
    return joint(raw, self.w24(x, logits))


def classify_features(self, h):
    raw, extra = h.w24_pair
    return self.core.id_backbone.cls_head.classify(raw) + self.w24.cls_head(extra)


def extrapolate_pair(h, *args):
    from experiments.pamf_ssl_research.source_receiver_extrapolation import extrapolate
    raw, extra = h.w24_pair
    return joint(extrapolate(raw, *args), extrapolate(extra, *args))


def attach(ref, arm):
    # Keep the original PAMF RNG stream and pair all four new initializations.
    with torch.random.fork_rng(devices=[]):
        ref.w24 = W24(arm, ref.response)
    ref.features = MethodType(features, ref)
    ref.classify_features = MethodType(classify_features, ref)


@contextmanager
def port(module, arm, *, diagnostic=False):
    from experiments.pamf_ssl_research import hard_pl_receiver_extrapolation_objective as rxe
    original, old_rxe = module.install, rxe.extrapolate

    def install(model, cfg):
        model = original(model, cfg)
        ref = model.id_backbone.encoder
        attach(ref, arm)
        if diagnostic:
            # The smoke alone overlays an unchanged real source E20. Start
            # missing W24 tensors at their scratch values. All real loads strict.
            def add_scratch(m, state, prefix, *unused):
                state.update({prefix + k: v for k, v in m.state_dict().items()})
            ref.w24._register_load_state_dict_pre_hook(add_scratch, with_module=True)
        return model

    module.install, rxe.extrapolate = install, extrapolate_pair
    try:
        yield
    finally:
        module.install, rxe.extrapolate = original, old_rxe
