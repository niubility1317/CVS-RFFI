"""Continue a frozen native recovery with a real-gain prior and two DURA CG steps."""

from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from experiments.pamf_action_restore.operators import Action
from experiments.pamf_lora_main.dura_real_gain_observation_increment import ObservationIncrement
from experiments.pamf_lora_main.dura_real_gain_unified_spectral_precision import rms
from experiments.pamf_r65_inference.program import reused_map
from experiments.pamf_restoration.models import zero_output


BANDS = 32


class ContinuationContext(NamedTuple):
    parent: torch.Tensor
    state: torch.Tensor
    observed: torch.Tensor
    coarse: torch.Tensor
    gain_delta: torch.Tensor
    stage_delta: torch.Tensor
    raw_innovation: torch.Tensor
    neutral: torch.Tensor
    scale: torch.Tensor
    strength: torch.Tensor
    variance: torch.Tensor
    kernel: torch.Tensor
    main: torch.Tensor
    image: torch.Tensor

    def take(self, indices):
        return ContinuationContext(*(value[indices] for value in self))

    def action(self):
        return Action(self.kernel, self.main, self.image)


class ContinuationIncrement(ObservationIncrement):
    """Predict real frequency gains for the next prior, without a phase-edit head."""

    def __init__(self, source):
        super().__init__(source)
        self.priors.requires_grad_(False)
        self.continuation = nn.Sequential(
            nn.Conv1d(8, 32, 5, padding=2, padding_mode='circular'), nn.SiLU(),
            nn.Conv1d(32, 32, 5, padding=4, dilation=2, padding_mode='circular'), nn.SiLU(),
            zero_output(nn.Conv1d(32, 5, 1)),
        )

    @torch.no_grad()
    def describe(self, context, action, stages=None):
        first, parent, _ = super().refine(context, action) if stages is None else stages
        state = parent / context.scale
        variance = context.variance.reshape(len(state), 1)
        innovation = action.adjoint(context.observed - action(state))
        neutral = reused_map(action, state, state, variance, innovation)
        return ContinuationContext(parent, state, context.observed, context.coarse, context.local - state,
                                   state - first / context.scale, innovation, neutral, context.scale,
                                   context.strength, variance, context.kernel, context.main, context.image)

    def proposal(self, context):
        amplitude = rms(context.state)
        innovation = amplitude * context.raw_innovation / rms(context.raw_innovation)
        signals = torch.stack((context.state, context.gain_delta, context.stage_delta, innovation), dim=1)
        spectrum = torch.fft.fftshift(torch.fft.fft(signals, norm='ortho'), dim=-1)
        power = F.adaptive_avg_pool1d(spectrum.abs().square(), BANDS)
        cross = F.adaptive_avg_pool1d((spectrum[:, :1].conj() * spectrum[:, 1:]).real, BANDS)
        relative = (power / amplitude.square().unsqueeze(1)).log1p()
        alignment = (cross / (power[:, :1] * power[:, 1:]).clamp_min(1e-20).sqrt()).clamp(-1., 1.)
        log_variance = context.variance.log().clamp(-16, 4).unsqueeze(-1).expand(-1, 1, BANDS) / 8.
        bands = self.continuation(torch.cat((relative, alignment, log_variance), dim=1)).tanh()
        gain = F.interpolate(bands[:, :4], size=context.state.shape[-1], mode='linear', align_corners=False)
        shift = torch.fft.ifft(torch.fft.ifftshift((gain * spectrum).sum(1), dim=-1), norm='ortho')
        prior = context.state + .30 * shift
        observed_step = .65 * bands[:, 4].mean(-1, keepdim=True) * (context.neutral - context.state)
        return prior, observed_step

    def readout(self, context, action, proposal, *, mode='current'):
        prior, observed_step = proposal
        if mode == 'current':
            solved = reused_map(action, prior, context.state, context.variance, context.raw_innovation)
            update = solved - context.neutral
        elif mode == 'coarse':
            innovation = action.adjoint(context.observed - action(context.coarse))
            baseline = reused_map(action, context.state, context.coarse, context.variance, innovation)
            solved = reused_map(action, prior, context.coarse, context.variance, innovation)
            update = solved - baseline
        elif mode == 'without_projection':
            update = prior - context.state
        else:
            raise ValueError('Expected a registered continuation solve mode')
        edit = update + observed_step
        budget = (.025 + .40 * context.strength) * rms(context.state)
        bounded = edit * (budget / rms(edit)).clamp_max(1.)
        return context.parent + context.scale * bounded

    def restore_cached(self, context):
        return self.readout(context, context.action(), self.proposal(context))

    def refine(self, context, action):
        stages = super().refine(context, action)
        description = self.describe(context, action, stages)
        return description.parent, self.readout(description, action, self.proposal(description)), stages[2]
