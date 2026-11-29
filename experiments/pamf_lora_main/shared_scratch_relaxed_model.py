"""Packet-relaxed physical correction of a scratch-trained real-gain prior."""

import torch
from torch import nn

from experiments.pamf_lora_main.shared_scratch_model import ScratchDuraRealGain
from experiments.pamf_uncertainty_restore.models import weighted_map


class ScratchRelaxedDuraRealGain(ScratchDuraRealGain):
    """Common scratch restorer with learned packet-level physical relaxation."""

    def __init__(self):
        super().__init__()
        self.relax = nn.Sequential(nn.Linear(3, 32), nn.SiLU(), nn.Linear(32, 1))
        nn.init.zeros_(self.relax[-1].weight)
        nn.init.constant_(self.relax[-1].bias, -2.)

    def forward(self, received):
        prior, observed, scale, action, variance = super().forward(received, return_context=True)
        normalized = prior / scale
        mapped = weighted_map(action, observed, normalized, variance[:, None].expand_as(observed.real),
                              steps=2, initial=normalized)
        power = observed.abs().square().mean(-1).clamp_min(1e-12)
        residual = (observed-action(normalized)).abs().square().mean(-1) / power
        correction = (mapped-normalized).abs().square().mean(-1) / power
        features = torch.stack((residual, correction, variance/power), -1).clamp_min(0).log1p()
        weight = self.relax(features).sigmoid()
        return prior + scale*weight*(mapped-normalized)
