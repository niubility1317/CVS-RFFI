"""Two-stage native IQ recovery with a real-gain proposal and a physical correction."""

from typing import NamedTuple

import torch
from torch import nn

from experiments.pamf_lora_main.unified_inherited_fusion import rms
from experiments.pamf_lora_main.unified_native_engine import validate_native_iq
from experiments.pamf_r46_cuda_graph.program import StaticAction
from experiments.pamf_r65_inference.program import reused_map
from experiments.pamf_restoration.models import complex_iq, pair, zero_output


class FusionContext(NamedTuple):
    reference: torch.Tensor
    alternate: torch.Tensor
    observed: torch.Tensor
    scale: torch.Tensor
    kernel: torch.Tensor
    main: torch.Tensor
    image: torch.Tensor
    variance: torch.Tensor

    def action(self):
        return StaticAction(self.kernel, self.main, self.image)


class GainPhysicalSteps(nn.Module):
    GROUPS = 8
    GAIN_LIMIT = .18
    PHYSICAL_LIMIT = .35
    OUTPUT_LIMIT = .25

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(8, 24, 7, padding=3, padding_mode='circular'), nn.SiLU(),
            nn.Conv1d(24, 24, 5, padding=2, padding_mode='circular'), nn.SiLU(),
        )
        self.gain = zero_output(nn.Conv1d(24, 1, 1))
        self.step = zero_output(nn.Linear(24, 1))

    @staticmethod
    def bounded(delta, radius):
        return delta * (radius / rms(delta)).clamp_max(1.)

    def spectrum(self, iq):
        return torch.fft.fft(iq.unflatten(-1, (self.GROUPS, -1)), norm='ortho')

    def proposal(self, current, anchor, alternate, observation, residual, scale, logvar):
        # Only the alternate magnitude is used. The gain inherits the current phase.
        cross = current * observation.conj()
        coherence = cross / (current.abs() * observation.abs()).clamp_min(1.e-6)
        magnitudes = tuple((x.abs() / scale).log1p() for x in (current, anchor, observation, alternate, residual))
        features = torch.stack((*magnitudes, coherence.real, coherence.imag, logvar.expand_as(current.real)), dim=2)
        features = self.features(features.clamp(-8., 8.).flatten(0, 1))
        gain = self.GAIN_LIMIT * self.gain(features).squeeze(1).tanh().unflatten(0, current.shape[:2])
        pooled = features.mean(-1).unflatten(0, current.shape[:2]).mean(1)
        step = self.PHYSICAL_LIMIT * self.step(pooled).tanh()
        return torch.fft.ifft(gain * current, norm='ortho').flatten(1), step

    def forward(self, context, action, *, coupled):
        anchor = context.reference / context.scale
        alternate = context.alternate / context.scale
        observed = context.observed
        anchor_fft, alternate_fft, observed_fft = (self.spectrum(iq) for iq in (anchor, alternate, observed))
        scale = rms(anchor)
        spectrum_scale = scale[:, None]
        logvar = context.variance.log().clamp(-16, 4)[:, None, None] / 8
        delta = torch.zeros_like(anchor)
        zero = torch.zeros_like(anchor)
        for _ in range(2):
            current = anchor + delta
            residual = observed - action(current)
            gain_delta, step = self.proposal(self.spectrum(current), anchor_fft, alternate_fft, observed_fft,
                                              self.spectrum(residual), spectrum_scale, logvar)
            # The two arms have the same operations. Only the right-hand side changes.
            measured_gain = action(gain_delta)
            residual = residual - float(coupled) * measured_gain
            correction = reused_map(action, zero, zero, context.variance[:, None], action.adjoint(residual))
            correction = self.bounded(correction, scale)
            delta = self.bounded(delta + gain_delta + step * correction, self.OUTPUT_LIMIT * scale)
        return context.reference + context.scale * delta


class NativeGainPhysical(nn.Module):
    """Run both native paths, then use the same two-stage fusion on either sample grid."""

    def __init__(self, backbone, anchor, *, coupled):
        super().__init__()
        if anchor not in (1, 2):
            raise ValueError('Expected the source-selected complete reference')
        self.backbone = backbone.eval().requires_grad_(False)
        self.coupled = bool(coupled)
        self.steps = GainPhysicalSteps()
        self.register_buffer('posterior_reference', torch.tensor(anchor == 2))

    @torch.no_grad()
    def prepare(self, raw):
        local, _ = self.backbone.packet(raw, static_band=True)
        posterior, measurement, valid = self.backbone.physical.solve(raw, reuse_innovation=True)
        reference = torch.where(self.posterior_reference, posterior, local)
        alternate = torch.where(self.posterior_reference, local, posterior)
        action = measurement.action
        context = FusionContext(reference, alternate, measurement.normalized, measurement.scale,
                                action.kernel, action.main, action.image, measurement.sigma)
        return context, action, valid & torch.isfinite(local).all()

    def restore(self, context, action):
        return self.steps(context, action, coupled=self.coupled)

    def forward(self, received):
        validate_native_iq(received)
        paired = received.ndim == 3
        raw = complex_iq(received) if paired else received
        context, action, valid = self.prepare(raw)
        restored = self.restore(context, action)
        if not bool(valid & torch.isfinite(restored).all()):
            raise FloatingPointError('Invalid two-stage native restoration')
        return pair(restored) if paired else restored
