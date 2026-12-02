"""Scale the DURA correction solve by the current packet's action power."""

from math import log

import torch
from torch import nn

from experiments.pamf_action_restore.models import SCALE
from experiments.pamf_lora_main.dura_real_gain_joint_trajectory import frozen_references
from experiments.pamf_lora_main.dura_real_gain_observation_increment import Observation, ObservationIncrement
from experiments.pamf_lora_main.dura_real_gain_unified_spectral_precision import rms
from experiments.pamf_r65_inference.program import reused_map
from experiments.pamf_reception_restore.models import Core
from experiments.pamf_restoration.models import complex_iq, pair, zero_output


TILES = 8
EDIT_LIMIT = .45
PROFILE_FIELDS = ('action_power', 'nominal_variance', 'relative_latent_gain', 'relative_solved_gain',
                  'gain_retention', 'protection_strength')


def action_power(action, anchor, modeled_anchor):
    """An observable Gram scale in the packet's action coordinates."""
    coefficient_power = (action.main.abs().square() + action.image.abs().square()).mean(-1, keepdim=True)
    tap_power = action.kernel.abs().square().sum(-1, keepdim=True)
    anchor_power = modeled_anchor.abs().square().mean(-1, keepdim=True) / rms(anchor).square()
    return torch.maximum(anchor_power, coefficient_power * tap_power).clamp_min(1.e-10)


def solve_edit(action, proposal, power):
    """Two steps for (I + A* A / power) delta = proposal."""
    # For an isotropic normalized action, half the proposal is already the solution.
    # It also preserves a nonzero initialization gradient when the proposal head is zero.
    initial = .5 * proposal
    displacement_residual = -action.adjoint(action(initial))
    return reused_map(action, proposal, initial, SCALE**2 * power, displacement_residual)


class PositiveSpectralEdit(nn.Module):
    def __init__(self):
        super().__init__()
        self.gain = nn.Sequential(nn.Conv1d(5, 32, 5, padding=2, padding_mode='circular'), nn.SiLU(),
                                  nn.Conv1d(32, 32, 5, padding=4, dilation=2, padding_mode='circular'), nn.SiLU(),
                                  zero_output(nn.Conv1d(32, 1, 1)))

    def forward(self, observed, current, adjoint):
        waves = (observed / rms(observed), current / rms(current), adjoint / rms(adjoint))
        y, x, r = (torch.fft.fft(signal.unflatten(-1, (TILES, -1)), norm='ortho') for signal in waves)
        powers = tuple(z.abs().square() for z in (y, x, r))
        coherences = tuple((x.conj() * z).real / (powers[1] * p).clamp_min(1.e-10).sqrt()
                           for z, p in zip((y, r), (powers[0], powers[2]), strict=True))
        features = torch.stack((*(p.log1p() for p in powers), *(c.clamp(-1., 1.) for c in coherences)), dim=-2)
        score = self.gain(features.flatten(0, 1)).squeeze(1).reshape_as(x.real)
        # The real multiplier changes spectral magnitude and keeps the tile's carrier phase.
        delta = torch.expm1(log(1.5) * score.tanh()) * x
        return torch.fft.ifft(delta, norm='ortho').flatten(-2) * rms(current)


class CorrectionPrior(nn.Module):
    def __init__(self):
        super().__init__()
        self.temporal = Core(incoming=9, widths=(16, 24, 40, 64))
        self.spectral = PositiveSpectralEdit()

    def forward(self, observed, coarse, current, adjoint, log_noise, *, real_gain):
        scale = rms(observed)
        inputs = torch.cat((pair(observed / scale), pair(coarse / scale), pair(current / scale),
                            pair(adjoint / rms(adjoint)), log_noise), dim=1)
        temporal = .20 * rms(current) * complex_iq(self.temporal(inputs))
        gain = self.spectral(observed, current, adjoint) if real_gain else torch.zeros_like(temporal)
        return temporal, gain


class RelativeMapRecovery(ObservationIncrement):
    """Map a new positive spectral gain and a learned time-domain edit through the same action."""

    def __init__(self, source):
        nn.Module.__init__(self)
        self.source = source.eval().requires_grad_(False)
        self.anchor_type = source.anchor
        self.priors = nn.ModuleList(CorrectionPrior() for _ in range(2))

    @torch.no_grad()
    def observe(self, raw):
        observation = self.source.observation(raw)
        local, scale, observed, coarse, action, variance = observation
        ref = frozen_references(self.source, observation)
        context = Observation(observed, complex_iq(coarse), local / scale, scale, variance,
                              action.kernel, action.main, action.image, ref.anchor / scale, ref.anchor, ref.strength)
        return context, action

    def refine(self, context, action, *, real_gain=True, relative_scale=True, profile=False):
        observed, coarse, _, scale, variance = context[:5]
        anchor = context.solution
        current = anchor
        modeled = action(anchor)
        variance = variance[:, None]
        scale_power = action_power(action, anchor, modeled)
        solve_power = scale_power if relative_scale else variance / SCALE**2
        normalized_log_noise = ((variance / scale_power).log().clamp(-18., 6.) / 8.)
        log_noise = normalized_log_noise.unsqueeze(-1).expand(-1, 1, observed.shape[-1])
        limit = EDIT_LIMIT * rms(anchor)
        outputs, diagnostics = [], []
        for step, prior in enumerate(self.priors):
            adjoint = action.adjoint(observed - modeled)
            temporal, gain = prior(observed, coarse, current, adjoint, log_noise, real_gain=real_gain)
            update = solve_edit(action, temporal + gain, solve_power)
            if profile:
                no_gain = solve_edit(action, temporal, solve_power)
                proposed = gain.abs().square().mean(-1, keepdim=True).sqrt()
                transmitted = (update - no_gain).abs().square().mean(-1, keepdim=True).sqrt()
                reference = rms(anchor)
                keep = torch.where(proposed > 1.e-6 * reference, transmitted / proposed.clamp_min(1.e-20), 0.)
                diagnostics.append(torch.cat((scale_power, variance, proposed / reference, transmitted / reference,
                                              keep, context.strength), dim=1))
            displaced = (current - anchor) + context.strength * update
            limited = displaced * (limit / rms(displaced)).clamp_max(1.)
            current = anchor + limited
            outputs.append(context.anchor + scale * limited)
            if step == 0:
                modeled = action(current)
        parts = (outputs[0], outputs[1], context.anchor)
        return (parts, torch.stack(diagnostics, dim=1)) if profile else parts
