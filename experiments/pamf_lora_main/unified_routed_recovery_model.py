"""Select raw, synchronization, local spectral recovery, or their composition."""

import torch
from torch import nn

from experiments.pamf_lora_main.unified_packet_selector import BASE_FEATURES, choose_route, packet_features
from experiments.pamf_lora_main.unified_sync_gain_model import (
    MAX_CYCLES, MAX_SHIFT, IQSynchronizer, advance, decode_discrete, undo_ramp,
)
from experiments.pamf_lora_main.unified_window_restorer import (
    GAIN_BOUND, PHASE_BOUND, WINDOW, overlap_spectrum, window_features, window_spectrum,
)


BAND = 8
ADVANTAGE = .06
ROUTES = ('raw', 'sync', 'spectral', 'fused')


class LocalSpectralInverse(nn.Module):
    """Predict a bounded gain and residual phase per local frequency group."""

    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(8, 16, (3, 5), padding=(1, 2)), nn.SiLU(),
            nn.Conv2d(16, 24, (3, 5), padding=(1, 2)), nn.SiLU(),
            nn.AvgPool2d((1, BAND)),
            nn.Conv2d(24, 2, 1),
        )
        self.register_buffer('window', torch.hann_window(WINDOW).sqrt())
        self.register_buffer('frequency', 2 * torch.fft.fftfreq(WINDOW))
        self.register_buffer('hop_phase', 1 - 2 * (torch.arange(WINDOW) % 2))
        nn.init.zeros_(self.encoder[-1].weight)
        nn.init.zeros_(self.encoder[-1].bias)

    def responses(self, spectrum):
        corrections = self.encoder(window_features(spectrum, self.frequency, self.hop_phase)).tanh()
        gain = 1 + GAIN_BOUND * corrections[:, 0]
        phase = 2 * PHASE_BOUND * corrections[:, 1]
        return torch.polar(gain, phase)

    def analyse(self, received):
        scale = received.abs().square().mean(-1, keepdim=True).clamp_min(1.e-12).sqrt()
        return window_spectrum(received / scale, self.window), scale

    def synthesize(self, received, spectrum, scale, gain):
        edit = spectrum * (gain.repeat_interleave(BAND, dim=-1) - 1)
        return received + scale * overlap_spectrum(edit, self.window)

    def forward(self, received):
        spectrum, scale = self.analyse(received)
        return self.synthesize(received, spectrum, scale, self.responses(spectrum))


class UnifiedRoutedRestorer(nn.Module):
    """Use common native-grid branches and an IQ-only utility readout."""

    def __init__(self):
        super().__init__()
        self.sync = IQSynchronizer()
        self.spectral = LocalSpectralInverse()
        width = BASE_FEATURES + 64 + 7
        self.ranker = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 64), nn.SiLU(), nn.Linear(64, 3))
        nn.init.zeros_(self.ranker[-1].weight)
        nn.init.zeros_(self.ranker[-1].bias)

    def options(self, received):
        if (received.ndim != 2 or not received.shape[0] or received.shape[-1] not in (256, 8192)
                or not received.is_complex()):
            raise ValueError('Expected a nonempty batch of complex 256- or 8192-sample packets')
        hidden = self.sync.encode(received)
        timing, ramp, vector = self.sync.timing(hidden), self.sync.ramp(hidden), self.sync.phase(hidden)
        delay = decode_discrete(timing, MAX_SHIFT)
        cycles = decode_discrete(ramp, MAX_CYCLES)
        phase = torch.atan2(vector[:, 1], vector[:, 0])
        spectral = self.spectral(received)
        synced = advance(undo_ramp(received, cycles, phase), delay, keep=received)
        fused = advance(undo_ramp(spectral, cycles, phase), delay, keep=received)
        options = torch.stack((received, synced, spectral, fused), dim=1)
        state = torch.stack((
            delay / MAX_SHIFT, cycles / MAX_CYCLES,
            timing.softmax(-1).amax(1), ramp.softmax(-1).amax(1),
            vector[:, 0], vector[:, 1], vector.norm(dim=-1),
        ), dim=1)
        return options, torch.cat((packet_features(options), hidden, state), dim=1)

    def forward(self, received, *, return_branches=False):
        options, features = self.options(received)
        routes = choose_route(self.ranker(features), ADVANTAGE)
        selected = options[torch.arange(len(received), device=received.device), routes]
        if return_branches:
            return selected, options, routes
        return selected
