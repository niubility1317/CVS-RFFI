"""Shared real-gain anchor with bounded DURA refinement."""

import copy
import math

import torch
from torch import nn

from experiments.pamf_action_restore.models import SCALE
from experiments.pamf_lora_main.shared_innovation_model import RealInnovation
from experiments.pamf_lora_main.shared_scratch_model import PacketActionEstimator
from experiments.pamf_reception_restore.models import ComplexTFUNet, Core
from experiments.pamf_restoration.models import complex_iq, pair
from experiments.pamf_uncertainty_restore.models import weighted_map


RADIUS = .10


class SharedProtectedAnchorDura(nn.Module):
    """Train the real-gain anchor separately from its three DURA updates."""

    def __init__(self):
        super().__init__()
        self.coarse = ComplexTFUNet()
        self.estimator = PacketActionEstimator()
        prior = Core(incoming=9)
        self.priors = nn.ModuleList([prior, copy.deepcopy(prior), copy.deepcopy(prior)])
        self.gain = RealInnovation()
        self.phase_tracker = nn.Sequential(
            nn.Conv1d(4, 16, 9, padding=4),
            nn.SiLU(),
            nn.Conv1d(16, 1, 5, padding=2),
        )
        nn.init.zeros_(self.phase_tracker[-1].weight)
        nn.init.zeros_(self.phase_tracker[-1].bias)

    def forward(self, received, *, return_trajectory=False):
        if received.ndim != 2 or received.shape[-1] not in (256, 8192) or not received.is_complex():
            raise ValueError('Expected a complex 256- or 8192-sample packet')
        scale = received.abs().square().mean(-1, keepdim=True).clamp_min(1e-12).sqrt()
        observed = received / scale
        incoming = pair(observed)
        coarse = self.coarse(incoming)
        estimate = complex_iq(coarse)
        angle = math.pi * self.phase_tracker(torch.cat((incoming, coarse), 1))[:, 0].tanh()
        phase = torch.polar(torch.ones_like(angle), angle)
        aligned_update = self.gain(observed * phase.conj(), estimate * phase.conj())
        anchor = estimate + phase * aligned_update
        if return_trajectory:
            trajectory = {'raw': received, 'anchor': scale * anchor}

        center = anchor.detach()
        center_iq = pair(center)
        # Per-packet L2 ratios equal the corresponding RMS ratios at fixed length.
        radius = RADIUS * torch.linalg.vector_norm(center, dim=-1, keepdim=True)
        action, variance = self.estimator(incoming, center_iq)
        logvar = (variance.log().clamp(-16, 4) / 8)[:, None, None].expand(-1, 1, received.shape[-1])
        current = center
        for index, prior in enumerate(self.priors, start=1):
            innovation = pair(action.adjoint(observed - action(current)))
            innovation = innovation / (innovation.square().mean((1, 2), keepdim=True) + 1e-6).sqrt()
            context = torch.cat((incoming, center_iq, pair(current), innovation, logvar), 1)
            proposal = center + SCALE * complex_iq(prior(context))
            mapped = weighted_map(action, observed, proposal, variance, steps=2, initial=current)
            delta = mapped - center
            denominator = torch.maximum(torch.linalg.vector_norm(delta, dim=-1, keepdim=True), radius)
            fraction = radius / denominator.masked_fill(denominator == 0, 1.)
            current = center + fraction * delta
            if return_trajectory:
                trajectory[f'map{index}'] = scale * current

        if return_trajectory:
            trajectory['final'] = trajectory['map3']
            return trajectory
        return scale * current
