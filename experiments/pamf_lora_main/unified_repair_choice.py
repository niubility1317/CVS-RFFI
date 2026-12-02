"""Select a complete bounded recovery using source-taught repair outcomes."""

import torch
from torch import nn
from torch.nn import functional as F

from experiments.pamf_lora_main.unified_inherited_fusion import rms
from experiments.pamf_lora_main.unified_packet_selector import POOL_SEGMENTS, SEGMENTED_FEATURES, packet_features


CHOICES = ('anchor', 'frame', 'frequency', 'joint')
AXES = ((True, False), (False, True), (True, True))
FIXED_THRESHOLD = .50


class RepairChoiceFusion(nn.Module):
    """Generate the same hypotheses and run the same IQ-only rule at both lengths."""

    def __init__(self, proposal):
        super().__init__()
        self.proposal = proposal.eval().requires_grad_(False)
        width = SEGMENTED_FEATURES + 4 * POOL_SEGMENTS
        self.policy = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 64), nn.SiLU(),
                                    nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, len(CHOICES)))
        nn.init.zeros_(self.policy[-1].weight)
        nn.init.zeros_(self.policy[-1].bias)
        self.register_buffer('threshold', torch.tensor(1.))

    def options(self, received, reference, alternate):
        scale, demodulation, hidden = self.proposal.prepare(received, reference, alternate)
        point = self.proposal.pointwise(hidden).squeeze(1)
        waves = [reference]
        for frames, bins in AXES:
            adjacent = self.proposal.adjacent_spectrum(hidden, frames=frames, bins=bins)
            spectrum = point * demodulation + adjacent * demodulation
            waves.append(self.proposal.apply_edit(reference, scale, spectrum))
        return torch.stack(waves, dim=1)

    @staticmethod
    def features(received, alternate, options):
        anchor = options[:, 0]
        scale = rms(anchor)
        received, alternate, anchor = (wave / scale for wave in (received, alternate, anchor))
        raw_change, branch_change = received - anchor, alternate - anchor
        agreement = raw_change * branch_change.conj()
        agreement = agreement / (1. + raw_change.abs() * branch_change.abs())
        local = torch.stack((raw_change.abs().log1p(), branch_change.abs().log1p(),
                            agreement.real, agreement.imag), dim=1)
        context = F.adaptive_avg_pool1d(local, POOL_SEGMENTS).flatten(1)
        return torch.cat((packet_features(options, segmented=True), context), dim=1)

    def decision(self, features):
        logits = self.policy(features)
        return logits[:, 0].sigmoid(), 1 + logits[:, 1:].argmax(1)

    @staticmethod
    def select(likelihood, suggested, threshold):
        return torch.where(likelihood > threshold, suggested, 0)

    def choices(self, received, reference, alternate):
        options = self.options(received, reference, alternate)
        likelihood, suggested = self.decision(self.features(received, alternate, options))
        fixed = self.select(likelihood, suggested, FIXED_THRESHOLD)
        calibrated = self.select(likelihood, suggested, self.threshold)
        return options, (fixed, calibrated)

    def forward(self, received, reference, alternate):
        options, (_, selected) = self.choices(received, reference, alternate)
        return options[torch.arange(len(options), device=options.device), selected]
