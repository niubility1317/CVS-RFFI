"""Apply a source-calibrated observation precision map inside the full native solve."""

import torch
from torch import nn

from experiments.pamf_action_restore.models import SCALE
from experiments.pamf_lora_main.unified_inherited_fusion import rms
from experiments.pamf_lora_main.unified_native_engine import validate_native_iq
from experiments.pamf_r65_inference.program import reused_map
from experiments.pamf_restoration.models import complex_iq, pair, zero_output


WINDOW = 32
RMS_LIMIT = .08


def window_mean(values):
    return values.unflatten(-1, (-1, WINDOW)).mean(-1)


def power(values):
    return window_mean(values.abs().square())


def precision_features(frame, measurement, local):
    action = measurement.action
    observed = frame.observed
    coarse_residual = observed - action(complex_iq(frame.coarse))
    local_residual = observed - action(local / frame.scale)
    variance = measurement.sigma[:, None].clamp_min(1.e-7)
    a, b = power(coarse_residual), power(local_residual)
    cross = window_mean(coarse_residual * local_residual.conj())
    coherence = cross / ((a + .01*variance) * (b + .01*variance)).sqrt()
    return torch.stack(((a/variance).log1p(), (b/variance).log1p(), (power(observed)/variance).log1p(),
                        coherence.real, coherence.imag, (a-b) / (a+b+variance)), dim=1).clamp(-8., 8.)


def observed_error_target(measurement, clean):
    """Measure paired forward-model error instead of requiring a known channel."""
    projected = measurement.action(clean / measurement.scale)
    observed = measurement.normalized
    coefficient = (observed * projected.conj()).mean(-1, keepdim=True)
    coefficient = coefficient / projected.abs().square().mean(-1, keepdim=True).clamp_min(1.e-8)
    error = power(observed - coefficient * projected)
    return error / error.mean(-1, keepdim=True).clamp_min(1.e-7)


class LocalObservationPrecision(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv1d(6, 24, 3, padding=1), nn.SiLU(),
            nn.Conv1d(24, 24, 3, padding=1), nn.SiLU(),
            zero_output(nn.Conv1d(24, 1, 1)),
        )

    def forward(self, features):
        offsets = self.layers(features).squeeze(1).tanh()
        return 1. + .25 * (offsets - offsets.mean(-1, keepdim=True))


def prior_state(core, frame, measurement, current, log_variance):
    action = measurement.action
    difference = frame.observed - action(current)
    backprojected = action.adjoint(difference)
    innovation = pair(backprojected)
    innovation = innovation / (innovation.square().mean((1, 2), keepdim=True) + 1.e-6).sqrt()
    inputs = torch.cat((frame.received, frame.coarse, pair(current), innovation, log_variance), 1)
    proposal = complex_iq(frame.coarse + SCALE*core(inputs))
    return proposal, backprojected, difference


def map_step(measurement, current, prior, shift=None):
    proposal, backprojected, difference = prior
    return reused_map(measurement.action, proposal, current, measurement.sigma[:, None], backprojected,
                      precision_shift=shift, measurement_innovation=difference)


def paired_trajectories(priors, frame, measurement, weights, archived_posterior=None):
    current = complex_iq(frame.coarse)
    log_variance = measurement.sigma[:, None, None].log().clamp(-16, 4) / 8
    log_variance = log_variance.expand(-1, 1, current.shape[-1])
    shift = (weights - 1.).repeat_interleave(WINDOW, dim=-1)

    initial = prior_state(priors[0], frame, measurement, current, log_variance)
    early = map_step(measurement, current, initial, shift)
    original = map_step(measurement, current, initial)
    early = map_step(measurement, early, prior_state(priors[1], frame, measurement, early, log_variance))
    original = map_step(measurement, original, prior_state(priors[1], frame, measurement, original, log_variance))
    early = map_step(measurement, early, prior_state(priors[2], frame, measurement, early, log_variance))
    final = prior_state(priors[2], frame, measurement, original, log_variance)
    late = map_step(measurement, original, final, shift)
    reference = (map_step(measurement, original, final) * frame.scale
                 if archived_posterior is None else archived_posterior)
    return reference, early * frame.scale, late * frame.scale


class NativeStagePrecision(nn.Module):
    """Keep complete original branches and transfer only a change in the posterior."""

    def __init__(self, backbone, anchor):
        super().__init__()
        if anchor not in (1, 2) or len(backbone.physical.priors) != 3:
            raise ValueError('Expected the lawful full native three-stage model')
        self.backbone = backbone.eval().requires_grad_(False)
        self.register_buffer('physical_reference', torch.tensor(anchor == 2))
        self.precision = LocalObservationPrecision()

    def context(self, received):
        physics = self.backbone.physical
        frame = physics.prepare_coarse(received)
        return frame, physics.measure(frame, reuse_innovation=True)

    def transfer(self, reference, posterior, changed):
        matched = (reference * posterior.conj()).mean(-1, keepdim=True)
        matched = matched / posterior.abs().square().mean(-1, keepdim=True).clamp_min(1.e-8)
        factor = torch.where(self.physical_reference, torch.ones_like(matched), matched)
        update = factor * (changed - posterior)
        return reference + update * (RMS_LIMIT * rms(reference) / rms(update)).clamp_max(1.)

    def solve(self, received, local, reference=None, posterior=None):
        frame, measurement = self.context(received)
        weights = self.precision(precision_features(frame, measurement, local))
        baseline, early, late = paired_trajectories(
            self.backbone.physical.priors, frame, measurement, weights, posterior)
        if reference is None:
            reference = torch.where(self.physical_reference, baseline, local)
        outputs = self.transfer(reference, baseline, early), self.transfer(reference, baseline, late)
        valid = torch.stack([t.isfinite().all() for t in (*outputs, baseline, early, late, weights)]).all()
        return reference, (*outputs, valid & (measurement.sigma > 0).all())

    def cached_readouts(self, received, reference, alternate):
        local = torch.where(self.physical_reference, alternate, reference)
        posterior = torch.where(self.physical_reference, reference, alternate)
        return self.solve(received, local, reference, posterior)[1]

    def forward(self, received):
        validate_native_iq(received)
        paired = received.ndim == 3
        raw = complex_iq(received) if paired else received
        local, _ = self.backbone.packet(raw, static_band=True)
        _, (restored, _, valid) = self.solve(raw, local)
        if not bool(valid):
            raise FloatingPointError('Invalid locally weighted native restoration')
        return pair(restored) if paired else restored
