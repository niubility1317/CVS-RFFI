"""Choose among outputs of one common input-anchored restoration network."""

import torch
from torch import nn

from experiments.pamf_lora_main.unified_input_restorer import bounded_physical_output


ROUTES = ('raw', 'amplitude', 'physical', 'fused')
ADVANTAGE = .10


def moments(signal):
    return torch.stack((signal.mean(-1), signal.square().mean(-1).sqrt(), signal.amax(-1)), dim=-1)


def packet_features(options):
    observed = options[:, 0]
    scale = observed.abs().square().mean(-1, keepdim=True).clamp_min(1.e-12).sqrt()
    options = options / scale[:, None]
    observed = options[:, 0]
    spectra = torch.fft.fft(options, norm='ortho').abs().log1p()
    correlations = torch.stack([(observed[:, lag:] * observed[:, :-lag].conj()).mean(-1)
                                for lag in (1, 4, 16)], dim=-1)
    edits = options[:, 1:] - observed[:, None]
    spectral_edits = (spectra[:, 1:] - spectra[:, :1]).abs()
    alignments = (edits * observed[:, None].conj()).mean(-1)
    candidate_features = torch.cat((moments(edits.abs()), moments(spectral_edits),
                                    alignments.real.unsqueeze(-1), alignments.imag.unsqueeze(-1)), dim=-1)
    return torch.cat((moments(observed.abs()), moments(spectra[:, 0]), correlations.real, correlations.imag,
                      candidate_features.flatten(1)), dim=-1)


def choose_route(scores):
    best, route = scores.max(dim=1)
    return torch.where(best > ADVANTAGE, route + 1, 0)


class UnifiedPacketSelector(nn.Module):
    """Use received IQ and deterministic restoration outputs, with direct input as the fallback."""

    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        self.ranker = nn.Sequential(nn.LayerNorm(36), nn.Linear(36, 32), nn.SiLU(), nn.Linear(32, 3))
        nn.init.zeros_(self.ranker[-1].weight)
        nn.init.zeros_(self.ranker[-1].bias)

    def options(self, received):
        fused, amplitude, physical = self.backbone(received, return_branches=True)
        bounded = bounded_physical_output(received, physical)
        return torch.stack((received, amplitude, bounded, fused), dim=1)

    def forward(self, received):
        options = self.options(received)
        route = choose_route(self.ranker(packet_features(options)))
        rows = torch.arange(len(options), device=options.device)
        return options[rows, route]
