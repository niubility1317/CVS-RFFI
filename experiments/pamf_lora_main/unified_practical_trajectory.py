"""Fuse native endpoint and unrolled-stage corrections around the direct incumbent."""

from typing import NamedTuple

import torch
from torch import nn

from experiments.pamf_lora_main.unified_final_residual_fusion import FinalFusionContext, FinalResidualHead, block_mean
from experiments.pamf_lora_main.unified_inherited_fusion import rms
from experiments.pamf_lora_main.unified_native_engine import validate_native_iq
from experiments.pamf_lora_main.unified_observable_repair import align_unit
from experiments.pamf_lora_main.unified_stage_tail_cascade import terminal_gain
from experiments.pamf_restoration.models import complex_iq, pair


class WideTrajectory(NamedTuple):
    coarse: torch.Tensor
    first: torch.Tensor
    second: torch.Tensor
    final: torch.Tensor
    valid: torch.Tensor


class TrajectoryHead(FinalResidualHead):
    """Use two endpoint and two unrolled motion directions with an exact endpoint ablation."""

    def __init__(self):
        super().__init__()
        self.register_buffer('endpoint_mask', torch.tensor([1., 1., 0., 0.]).reshape(1, 4, 1), persistent=False)

    def prepare(self, received, output, strong, other, trace):
        scale = rms(output)
        anchor, reference = output / scale, strong / scale
        alternate = align_unit(other, anchor)
        raw = align_unit(received, anchor)
        physical_scale = rms(trace.final)
        aligned_final = trace.final / physical_scale
        dot = (anchor * aligned_final.conj()).mean(-1, keepdim=True)
        factor = torch.where(dot.abs() > 1.e-6, dot / dot.abs().clamp_min(1.e-6), 1.) / physical_scale
        directions = torch.stack((reference - anchor, alternate - anchor,
                                  (trace.second - trace.first) * factor,
                                  (trace.final - trace.second) * factor), dim=1)
        basis = directions / rms(directions).clamp_min(.10)
        relative = block_mean(basis * anchor[:, None].conj())
        power = torch.stack([block_mean(x.abs().square()).log1p() for x in (anchor, reference, alternate, raw)], dim=1)
        evidence = torch.cat((power, block_mean(directions.abs().square()).log1p(), relative.real, relative.imag), dim=1)
        return FinalFusionContext(output, strong, scale, basis, evidence.clamp(-8., 8.))

    def history_context(self, context, *, features, directions):
        evidence, basis = context.features, context.basis
        mask = self.endpoint_mask
        if not features:
            power, move, real, imag = evidence.split(4, dim=1)
            evidence = torch.cat((power, move * mask, real * mask, imag * mask), dim=1)
        if not directions:
            basis = basis * mask
        return context._replace(basis=basis, features=evidence)

    def output(self, context):
        return self.render(context)[1]

    def readouts(self, context):
        endpoint = self.history_context(context, features=False, directions=False)
        return self.output(endpoint), self.output(context)


class TrajectoryEvidenceHead(TrajectoryHead):
    """Use motion as evidence for a positive gain along the finished waveform."""

    def output(self, context):
        endpoint = self.history_context(context, features=True, directions=False)
        return self.render(endpoint)[0]


class NativeTrajectoryFusion(nn.Module):
    """Both formats run the same frozen physical trajectory and final complex correction."""

    head_type = TrajectoryHead

    def __init__(self, screened):
        super().__init__()
        self.screened = screened.eval().requires_grad_(False)
        self.head = self.head_type()

    def trace(self, received):
        physical = self.screened.model.physical
        frame = physical.prepare_coarse(received)
        final, _, valid, coarse, stages = physical.solve_prepared(
            frame, reuse_innovation=True, return_coarse=True, return_stages=True,
        )
        first, second, _ = stages
        return WideTrajectory(coarse, first, second, final, valid)

    def context(self, received, strong, other, trace):
        fusion = self.screened.fusion
        refined, refined_ok = fusion.refinement.selected(received)
        terminal = fusion.terminal_wave(received, strong, other)
        output = refined * (1. + terminal_gain(strong, terminal))
        context = self.head.prepare(received, output, strong, other, trace)
        return context, refined_ok & trace.valid & output.isfinite().all()

    def forward(self, native):
        validate_native_iq(native)
        paired = native.ndim == 3
        received = complex_iq(native) if paired else native
        trace = self.trace(received)
        local, _ = self.screened.model.packet(received, static_band=True)
        posterior = self.screened.posterior_reference
        strong = torch.where(posterior, trace.final, local)
        other = torch.where(posterior, local, trace.final)
        context, valid = self.context(received, strong, other, trace)
        restored = self.head.output(context)
        if not bool(valid & restored.isfinite().all()):
            raise FloatingPointError('Invalid native trajectory restoration')
        return pair(restored) if paired else restored


class NativeTrajectoryEvidenceGain(NativeTrajectoryFusion):
    """Use the same native branches with a phase-preserving evidence head."""

    head_type = TrajectoryEvidenceHead
