"""Learn legal source-only complex weights for frozen LoRa correction proposals."""

import torch
from torch import nn

from .w24_observation_residual import CHIRP_POINTS
from .w24_r31_candidate_span_oracle import build_span, fit_span


MIX_OBJECTIVE = 'r174_native_candidate_mix_w24_v1'
MIX_MODES = ('nominal', 'equal_mix', 'learned_mix')


def correlation(first, second):
    dot = (first.conj() * second).sum(-1)
    scale = first.norm(dim=-1) * second.norm(dim=-1)
    return dot / scale.clamp_min(1e-8)


def mixing_inputs(observed, base, nominal, origin, experts):
    root = nominal - origin
    difference = tuple(edit - nominal for edit in experts)
    direction = tuple(wave.unflatten(-1, (-1, CHIRP_POINTS)) for wave in (root, *difference))
    innovation = (observed - base - nominal).reshape_as(direction[0])
    dose = root.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    features = [(innovation.norm(dim=-1) / dose).log1p()]
    for candidate in direction:
        alignment = correlation(innovation, candidate)
        initial = correlation(direction[0], candidate)
        features.extend(((candidate.norm(dim=-1) / dose).log1p(), alignment.real, alignment.imag,
                         initial.real, initial.imag))
    return root, direction, torch.stack(features, dim=-1)


class CandidateMixer(nn.Module):
    def __init__(self):
        super().__init__()
        self.measure = nn.Sequential(nn.Linear(26, 48), nn.SiLU(), nn.Linear(48, 48))
        self.normalize = nn.LayerNorm(48)
        self.context = nn.MultiheadAttention(48, 4, batch_first=True)
        self.weights = nn.Linear(48, 10)
        nn.init.zeros_(self.weights.weight)
        nn.init.zeros_(self.weights.bias)

    def combine(self, features, direction):
        local = self.measure(features)
        signal = self.normalize(local)
        shared, _ = self.context(signal, signal, signal, need_weights=False)
        i, q = self.weights(local + shared).tanh().chunk(2, dim=-1)
        coefficients = 2. * torch.complex(i, q)
        return sum(vector * coefficients[..., index, None] for index, vector in enumerate(direction)).flatten(-2)

    def forward(self, features, direction, root, span, center, radius):
        learned = self.combine(features, direction)
        return fit_span(span, root + learned, root, center, radius)
