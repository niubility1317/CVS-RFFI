"""Two-stage native posterior with a local real-gain guide in both priors."""

import copy
from typing import NamedTuple

import torch
from torch import nn

from experiments.pamf_action_restore.models import SCALE
from experiments.pamf_lora_main.unified_inherited_fusion import rms
from experiments.pamf_lora_main.unified_native_engine import validate_native_iq
from experiments.pamf_r46_cuda_graph.program import StaticAction
from experiments.pamf_r65_inference.program import reused_map
from experiments.pamf_restoration.models import complex_iq, pair, zero_output


TEACHER_STAGES = (1, 2)


class PriorContext(NamedTuple):
    observed: torch.Tensor
    coarse: torch.Tensor
    local: torch.Tensor
    scale: torch.Tensor
    kernel: torch.Tensor
    main: torch.Tensor
    image: torch.Tensor
    sigma: torch.Tensor

    def action(self):
        return StaticAction(self.kernel, self.main, self.image)


def prior_context(frame, measurement, local):
    action = measurement.action
    return PriorContext(frame.observed, complex_iq(frame.coarse), local / frame.scale, frame.scale,
                        action.kernel, action.main, action.image, measurement.sigma)


class SpectralPriorGuide(nn.Module):
    """Use the local path's spectral magnitudes while preserving the proposal phase."""

    GROUPS = 8
    LIMIT = .20

    def __init__(self):
        super().__init__()
        self.predict = nn.Sequential(
            nn.Conv1d(5, 24, 7, padding=3, padding_mode='circular'), nn.SiLU(),
            nn.Conv1d(24, 24, 5, padding=2, padding_mode='circular'), nn.SiLU(),
            zero_output(nn.Conv1d(24, 1, 1)),
        )

    def spectrum(self, iq):
        return torch.fft.fft(iq.unflatten(-1, (self.GROUPS, -1)), norm='ortho')

    def forward(self, proposal, local_spectrum, observed_spectrum, residual, scale, noise):
        spectrum = self.spectrum(proposal)
        features = tuple((s.abs() / scale).log1p()
                         for s in (spectrum, local_spectrum, observed_spectrum, self.spectrum(residual)))
        features = torch.stack((*features, noise.expand_as(spectrum.real)), dim=2).flatten(0, 1)
        gain = self.LIMIT * self.predict(features.clamp(-8., 8.)).squeeze(1).tanh().unflatten(0, spectrum.shape[:2])
        return torch.fft.ifft(gain * spectrum, norm='ortho').flatten(1)


class NativeTwoStageBridge(nn.Module):
    """Keep both native paths and take the final state of the guided two-stage solve."""

    def __init__(self, backbone, anchor):
        super().__init__()
        if anchor not in (1, 2) or len(backbone.physical.priors) != 3:
            raise ValueError('Expected the lawful native local and three-stage physical paths')
        self.packet = backbone.packet.eval().requires_grad_(False)
        self.physical = copy.deepcopy(backbone.physical).eval().requires_grad_(False)
        self.physical.priors = copy.deepcopy(nn.ModuleList([backbone.physical.priors[i] for i in TEACHER_STAGES]))
        self.physical.priors.requires_grad_(True)
        self.guide = SpectralPriorGuide()
        self.register_buffer('local_center', torch.tensor(anchor == 1))

    @torch.no_grad()
    def prepare(self, raw):
        local, _ = self.packet(raw, static_band=True)
        frame = self.physical.prepare_coarse(raw)
        measurement = self.physical.measure(frame, reuse_innovation=True)
        return prior_context(frame, measurement, local), measurement.action

    def restore(self, context, action, *, guided=True):
        observed = context.observed
        center = torch.where(self.local_center, context.local, context.coarse)
        scale = rms(center)[:, None]
        incoming, base = pair(observed), pair(center)
        noise = context.sigma.log().clamp(-16, 4)[:, None, None] / 8
        logvar = noise.expand(-1, 1, observed.shape[-1])
        local_spectrum = self.guide.spectrum(context.local)
        observed_spectrum = self.guide.spectrum(observed)
        current, stages = center, []
        for core in self.physical.priors:
            residual = action.adjoint(observed - action(current))
            innovation = pair(residual)
            innovation = innovation / (innovation.square().mean((1, 2), keepdim=True) + 1.e-6).sqrt()
            proposal = complex_iq(base + SCALE * core(torch.cat((incoming, base, pair(current), innovation, logvar), 1)))
            adjustment = self.guide(proposal, local_spectrum, observed_spectrum, residual, scale, noise)
            current = reused_map(action, proposal + float(guided) * adjustment, current, context.sigma[:, None], residual)
            stages.append(current * context.scale)
        checks = [x.isfinite().all() for x in (*context, *stages)]
        valid = torch.stack((*checks, (context.sigma > 0).all())).all()
        return tuple(stages), valid

    def forward(self, received):
        validate_native_iq(received)
        paired = received.ndim == 3
        raw = complex_iq(received) if paired else received
        stages, valid = self.restore(*self.prepare(raw))
        if not bool(valid):
            raise FloatingPointError('Invalid native two-stage posterior')
        return pair(stages[-1]) if paired else stages[-1]
