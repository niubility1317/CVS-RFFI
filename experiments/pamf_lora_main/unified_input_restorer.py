"""Restore both native packet lengths with bounded corrections to the received IQ."""

import torch
from torch import nn

from experiments.pamf_action_restore.models import SCALE
from experiments.pamf_lora_main.shared_scratch_model import Core, PacketActionEstimator
from experiments.pamf_restoration.models import complex_iq, pair
from experiments.pamf_uncertainty_restore.models import weighted_map


GAIN_BOUND = .25
PHYSICAL_BOUND = .35


def limit_physical_edit(edit, power, cap):
    return edit * (cap / power.clamp_min(cap**2).sqrt())


def bounded_physical_output(received, physics):
    edit = physics - received
    power = edit.abs().square().mean(-1, keepdim=True)
    cap = PHYSICAL_BOUND * received.abs().square().mean(-1, keepdim=True).clamp_min(1.e-12).sqrt()
    return received + limit_physical_edit(edit, power, cap)


class UnifiedInputRestorer(nn.Module):
    """Real frequency gain and complex physical innovation around an input skip."""

    def __init__(self, *, project_map_steps=False):
        super().__init__()
        self.project_map_steps = project_map_steps
        self.estimator = PacketActionEstimator()
        self.prior = Core(incoming=7)
        self.spectral_gain = nn.Sequential(
            nn.Conv1d(4, 32, 5, padding=2, padding_mode='circular'),
            nn.SiLU(),
            nn.Conv1d(32, 32, 5, padding=2, padding_mode='circular'),
            nn.SiLU(),
            nn.Conv1d(32, 1, 1),
        )
        self.physical_weight = nn.Sequential(nn.Linear(3, 16), nn.SiLU(), nn.Linear(16, 1))
        for head in (self.spectral_gain[-1], self.physical_weight[-1]):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def estimate_action(self, received):
        if (received.ndim != 2 or received.shape[0] == 0
                or received.shape[-1] not in (256, 8192) or not received.is_complex()):
            raise ValueError('Expected a nonempty batch of complex 256- or 8192-sample packets')
        scale = received.abs().square().mean(-1, keepdim=True).clamp_min(1.e-12).sqrt()
        observed = received / scale
        original = pair(observed)
        action, variance = self.estimator(original, original)
        return observed, original, scale, action, variance

    def predict_observation(self, received, reference):
        _, _, scale, action, _ = self.estimate_action(received)
        return action(reference / scale) * scale

    def forward(self, received, *, return_branches=False, measurement_reference=None):
        observed, original, scale, action, variance = self.estimate_action(received)
        logvar = variance.log().clamp(-16, 4) / 8
        local_var = logvar[:, None, None].expand(-1, 1, observed.shape[-1])

        physical = observed
        for _ in range(2):
            residual = pair(action.adjoint(observed - action(physical)))
            residual = residual / (residual.square().mean((1, 2), keepdim=True) + 1.e-6).sqrt()
            prior_update = self.prior(torch.cat((original, pair(physical), residual, local_var), dim=1))
            prior = observed + SCALE * complex_iq(prior_update)
            physical = weighted_map(action, observed, prior, variance, steps=2, initial=physical)
            if self.project_map_steps:
                map_edit = physical - observed
                map_power = map_edit.abs().square().mean(-1, keepdim=True)
                physical = observed + limit_physical_edit(map_edit, map_power, PHYSICAL_BOUND)

        original_fft = torch.fft.fft(observed, norm='ortho')
        physical_fft = torch.fft.fft(physical, norm='ortho')
        spectral_difference = physical_fft - original_fft
        features = torch.stack((original_fft.abs(), physical_fft.abs(), spectral_difference.abs(),
                                (physical_fft * original_fft.conj()).real.abs()), dim=1)
        gain_delta = GAIN_BOUND * self.spectral_gain(features.log1p()).squeeze(1).tanh()
        amplitude_edit = torch.fft.ifft(gain_delta * original_fft, norm='ortho')

        edit = physical - observed
        edit_power = edit.abs().square().mean(-1, keepdim=True)
        bounded_edit = limit_physical_edit(edit, edit_power, PHYSICAL_BOUND)
        residual_power = (observed - action(physical)).abs().square().mean(-1, keepdim=True)
        gate_features = torch.cat((logvar[:, None], edit_power.log1p(), residual_power.log1p()), dim=1)
        weight = self.physical_weight(gate_features).tanh()
        fused = received + scale * (amplitude_edit + weight * bounded_edit)
        if measurement_reference is not None:
            return fused, received + scale * amplitude_edit, physical * scale, action(measurement_reference / scale) * scale
        if return_branches:
            return fused, received + scale * amplitude_edit, physical * scale
        return fused
