"""Choose among outputs of one common input-anchored restoration network."""

import torch
from torch import nn
from torch.nn import functional as F

from experiments.pamf_lora_main.unified_input_restorer import bounded_physical_output


ROUTES = ('raw', 'amplitude', 'physical', 'fused')
ADVANTAGE = .10
BASE_FEATURES, POOL_SEGMENTS = 36, 16
SEGMENTED_FEATURES = BASE_FEATURES + 14 * POOL_SEGMENTS


def moments(signal):
    return torch.stack((signal.mean(-1), signal.square().mean(-1).sqrt(), signal.amax(-1)), dim=-1)


def packet_features(options, *, segmented=False):
    observed = options[:, 0]
    scale = observed.abs().square().mean(-1, keepdim=True).clamp_min(1.e-12).sqrt()
    options = options / scale[:, None]
    observed = options[:, 0]
    spectra = torch.fft.fft(options, norm='ortho').abs().log1p()
    correlations = torch.stack([(observed[:, lag:] * observed[:, :-lag].conj()).mean(-1)
                                for lag in (1, 4, 16)], dim=-1)
    edits = options[:, 1:] - observed[:, None]
    spectral_edits = (spectra[:, 1:] - spectra[:, :1]).abs()
    local_alignment = edits * observed[:, None].conj()
    alignments = local_alignment.mean(-1)
    candidate_features = torch.cat((moments(edits.abs()), moments(spectral_edits),
                                    alignments.real.unsqueeze(-1), alignments.imag.unsqueeze(-1)), dim=-1)
    summary = torch.cat((moments(observed.abs()), moments(spectra[:, 0]), correlations.real, correlations.imag,
                         candidate_features.flatten(1)), dim=-1)
    if not segmented:
        return summary
    segments = torch.cat((observed.abs()[:, None], edits.abs(), local_alignment.real, local_alignment.imag,
                          spectra[:, :1], spectral_edits), dim=1)
    return torch.cat((summary, F.adaptive_avg_pool1d(segments, POOL_SEGMENTS).flatten(1)), dim=1)


def choose_route(scores, threshold=ADVANTAGE):
    best, route = scores.max(dim=1)
    return torch.where(best > threshold, route + 1, 0)


class UnifiedPacketSelector(nn.Module):
    """Use received IQ and deterministic restoration outputs, with direct input as the fallback."""

    def __init__(self, backbone, *, segmented=False):
        super().__init__()
        self.backbone = backbone
        self.segmented = segmented
        width = SEGMENTED_FEATURES if segmented else BASE_FEATURES
        hidden = 64 if segmented else 32
        self.ranker = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, hidden), nn.SiLU(), nn.Linear(hidden, 3))
        nn.init.zeros_(self.ranker[-1].weight)
        nn.init.zeros_(self.ranker[-1].bias)

    def options(self, received):
        fused, amplitude, physical = self.backbone(received, return_branches=True)
        bounded = bounded_physical_output(received, physical)
        return torch.stack((received, amplitude, bounded, fused), dim=1)

    def forward(self, received):
        options = self.options(received)
        route = choose_route(self.ranker(packet_features(options, segmented=self.segmented)))
        rows = torch.arange(len(options), device=options.device)
        return options[rows, route]
