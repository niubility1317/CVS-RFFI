"""Use packet real gain to condition every DURA prior and physical update."""

import torch
from torch import nn
from torch.nn import functional as F

from experiments.pamf_action_restore.models import SCALE
from experiments.pamf_lora_main.dura_real_gain_unified_spectral_precision import rms
from experiments.pamf_restoration.models import complex_iq, pair, zero_output
from experiments.pamf_uncertainty_restore.models import weighted_map


ANCHOR_EDIT_LIMIT = .20
BANDS = 32
ROUTING = 'stage_conditioned'


class StageConditionedRecovery(nn.Module):
    """Tie a real-gain conditioner across the three inherited R17 stages."""

    def __init__(self, original, anchor):
        super().__init__()
        if anchor not in ('real_gain', 'posterior'):
            raise ValueError('Expected a registered source anchor')
        self.original = original.requires_grad_(False)
        self.anchor = anchor
        self.conditioner = nn.Sequential(
            nn.Conv1d(7, 48, 5, padding=2, padding_mode='circular'),
            nn.SiLU(),
            nn.Conv1d(48, 48, 3, padding=1, padding_mode='circular'),
            nn.SiLU(),
            zero_output(nn.Conv1d(48, 4, 1)),
        )

    def condition(self, current, local, innovation, noise, fraction, trust):
        normalized = innovation * (rms(current) / rms(innovation))
        spectra = torch.fft.fft(torch.stack((current, local - current, normalized), dim=1), norm='ortho')
        stride = current.shape[-1] // BANDS
        power = F.avg_pool1d(spectra.abs().square(), stride)
        relative = (power / power[:, :1].mean(-1, keepdim=True).clamp_min(1e-12)).log1p()
        cross = F.avg_pool1d((spectra[:, :1].conj() * spectra[:, 1:]).real, stride)
        energy = (power[:, :1] * power[:, 1:]).clamp_min(1e-24).sqrt()
        alignment = (cross / energy).clamp(-1., 1.)
        meta = torch.stack((noise, torch.full_like(noise, fraction)), dim=1)
        controls = self.conditioner(torch.cat((relative, alignment, meta[..., None].expand(-1, -1, BANDS)), dim=1))
        controls = trust * controls
        gains = .25 * F.interpolate(controls[:, :3], size=current.shape[-1], mode='linear',
                                    align_corners=False).tanh()
        edit = torch.fft.ifft((gains * spectra).sum(1), norm='ortho')
        relaxation = .40 * controls[:, 3].mean(-1, keepdim=True).tanh()
        return current + edit, relaxation

    def observation(self, raw):
        local, _ = self.original.packet(raw)
        physical = self.original.physical
        scale = rms(raw).pow(physical.scale_exponent)
        observed = raw / scale
        received = pair(observed)
        coarse = physical.coarse(received)
        action, sigma = physical.estimator(received, coarse, variance_from_minimum=physical.variance_from_minimum)
        return local, scale, observed, coarse, action, sigma

    def observation_trust(self, observed, coarse, local, action, sigma):
        return 1.

    def observation_action(self, observed, coarse, local, action, sigma, trust):
        return action

    def condition_coarse(self, observed, coarse, local, action, trust, *, trace, sigma=None):
        return coarse, None

    def likelihood_reference(self, observed, local, action):
        return None

    def solver_variance(self, observed, current, local, residual, adjoint, sigma, fraction, trust, *, reference=None):
        return sigma

    def additional_prior(self, observed, local, action, sigma, trust):
        return None

    def prior_proposal(self, prior, features, stage):
        return prior(features)

    def solve_stage(self, action, observed, prior, variance, context, extra_prior, *, reuse):
        return weighted_map(action, observed, prior, variance, steps=2, initial=context, extra_prior=extra_prior)

    def refine_output(self, output, local, scale, observed, action, sigma, trust, *, trace):
        return output, None

    def recover(self, raw, *, trace=False, enable_extra_prior=True, enable_adaptive_likelihood=True,
                enable_output_refinement=True, reuse_warm_residual=True, enable_observation_action=True,
                enable_coarse_conditioning=True):
        local, scale, observed, coarse, action, sigma = self.observation(raw)
        physical = self.original.physical
        received = pair(observed)
        variance = sigma[:, None].expand_as(observed.real)
        noise = variance.log().clamp(-16, 4)[:, None] / 8
        native_local = local / scale
        trust = self.observation_trust(observed, coarse, native_local, action, sigma)
        if enable_observation_action:
            action = self.observation_action(observed, coarse, native_local, action, sigma, trust)
        extra_prior = self.additional_prior(observed, native_local, action, sigma, trust) if enable_extra_prior else None
        reference = self.likelihood_reference(observed, native_local, action) if enable_adaptive_likelihood else None
        coarse_trace = None
        if enable_coarse_conditioning:
            coarse, coarse_trace = self.condition_coarse(observed, coarse, native_local, action, trust,
                                                        trace=trace, sigma=sigma)
        retain_local = self.anchor == 'real_gain'
        current = native_local if retain_local else complex_iq(coarse)
        proposals = [] if trace else None
        stage_variances = [] if trace else None
        for index, prior in enumerate(physical.priors):
            fraction = index / (len(physical.priors) - 1)
            residual = observed - action(current)
            adjoint = action.adjoint(residual)
            innovation = pair(adjoint)
            innovation = innovation / (innovation.square().mean((1, 2), keepdim=True) + 1e-6).sqrt()
            context, relaxation = self.condition(current, native_local, adjoint, noise[:, 0, 0], fraction, trust)
            features = torch.cat((received, coarse, pair(context), innovation, noise), dim=1)
            proposal = coarse + SCALE * self.prior_proposal(prior, features, index)
            proposal = complex_iq(proposal) + (context - current)
            effective = sigma
            if enable_adaptive_likelihood:
                effective = self.solver_variance(observed, current, native_local, residual, adjoint, sigma,
                                                 fraction, trust, reference=reference)
            if proposals is not None:
                proposals.append(proposal)
                stage_variances.append(effective)
            solved = self.solve_stage(action, observed, proposal, effective, context, extra_prior,
                                      reuse=reuse_warm_residual)
            if retain_local:
                candidate = context + relaxation * (solved - context)
                delta = candidate - native_local
                cap = (ANCHOR_EDIT_LIMIT * native_local.norm(dim=1, keepdim=True)
                       / delta.norm(dim=1, keepdim=True).clamp_min(1e-8)).clamp_max(1.)
                current = native_local + cap * delta
            else:
                current = solved + relaxation * (context - solved)
        output = local + scale * (current - native_local) if retain_local else scale * current
        output_trace = None
        if enable_output_refinement:
            output, output_trace = self.refine_output(output, local, scale, observed, action, sigma, trust, trace=trace)
        restored = (output, local, output, relaxation)
        if proposals is not None:
            return restored, (torch.stack(proposals), scale, observed, action, sigma,
                              torch.stack(stage_variances), coarse_trace, extra_prior, output_trace)
        return restored

    def forward(self, received, *, return_parts=False, routing=ROUTING):
        paired = received.ndim == 3
        if paired:
            if received.shape[1:] != (2, 256) or received.dtype != torch.float32:
                raise ValueError('Expected native float32 WiSig I/Q [B,2,256]')
            received = complex_iq(received)
        elif received.ndim != 2 or received.shape[1:] != (8192,) or received.dtype != torch.complex64:
            raise ValueError('Expected native complex64 LoRa I/Q [B,8192]')
        if routing != ROUTING or not len(received):
            raise ValueError('Expected nonempty native stage-conditioned input')
        output, local, posterior, relaxation = self.recover(received)
        values = (output, local, posterior)
        if paired:
            values = tuple(pair(value) for value in values)
        return (*values, relaxation) if return_parts else values[0]
