"""Fuse a spectral prior update through the intact native final R17 solve."""

from typing import NamedTuple

import torch
from torch import nn

from experiments.pamf_lora_main.unified_final_residual_fusion import cap_output
from experiments.pamf_lora_main.unified_inherited_fusion import rms
from experiments.pamf_lora_main.unified_native_engine import validate_native_iq
from experiments.pamf_lora_main.unified_practical_two_stage import SpectralPriorGuide
from experiments.pamf_lora_main.unified_stage_tail_cascade import terminal_gain
from experiments.pamf_r46_cuda_graph.program import StaticAction
from experiments.pamf_r65_inference.program import reused_map
from experiments.pamf_restoration.models import complex_iq, pair


class FinalPriorContext(NamedTuple):
    reference: torch.Tensor
    strong: torch.Tensor
    current: torch.Tensor
    proposal: torch.Tensor
    final: torch.Tensor
    innovation: torch.Tensor
    local: torch.Tensor
    observed: torch.Tensor
    kernel: torch.Tensor
    main: torch.Tensor
    image: torch.Tensor
    variance: torch.Tensor
    gain_power: torch.Tensor
    alignment: torch.Tensor


def receiver_power(action):
    fir = action.kernel.abs().square().sum(-1, keepdim=True)
    mixing = (action.main.abs().square() + action.image.abs().square()).mean(-1, keepdim=True)
    return (fir * mixing).clamp_min(1.e-5)


def match_edit_size(reference, proposed, solved):
    raw, cg = proposed - reference, solved - reference
    raw_energy = raw.abs().square().mean(-1, keepdim=True)
    cg_energy = cg.abs().square().mean(-1, keepdim=True)
    shared = torch.minimum(raw_energy, cg_energy)
    raw_scale = (shared / raw_energy.clamp_min(1.e-30)).sqrt()
    cg_scale = (shared / cg_energy.clamp_min(1.e-30)).sqrt()
    return reference + raw_scale * raw, reference + cg_scale * cg


class NativeFinalPriorFusion(nn.Module):
    """Keep the native direct readout and transfer an evidence-guided final-stage displacement."""

    def __init__(self, screened):
        super().__init__()
        self.screened = screened.eval().requires_grad_(False)
        self.head = SpectralPriorGuide()

    def trajectory_end(self, received):
        physical = self.screened.model.physical
        frame = physical.prepare_coarse(received)
        step = physical.solve_prepared(frame, reuse_innovation=True, return_last_step=True)
        m = step.measurement
        final = reused_map(m.action, step.proposal, step.current, m.sigma[:, None], step.backprojected)
        return step, final

    def context(self, received, strong, other, step, final):
        m = step.measurement
        local = torch.where(self.screened.posterior_reference, other, strong) / m.scale
        fusion = self.screened.fusion
        refined, valid = fusion.refinement.selected(received)
        terminal = fusion.terminal_wave(received, strong, other)
        reference = refined * (1. + terminal_gain(strong, terminal))
        size = rms(final)
        dot = (reference / rms(reference) * (final / size).conj()).mean(-1, keepdim=True)
        phase = torch.where(dot.abs() > 1.e-6, dot / dot.abs().clamp_min(1.e-6), 1.)
        context = FinalPriorContext(reference, strong, step.current, step.proposal, final, step.backprojected,
            local, m.normalized, m.action.kernel, m.action.main, m.action.image, m.sigma[:, None],
            receiver_power(m.action), phase / size)
        return context, valid & step.valid & reference.isfinite().all() & final.isfinite().all()

    def render(self, ctx, action=None):
        action = StaticAction(ctx.kernel, ctx.main, ctx.image) if action is None else action
        scale = rms(ctx.proposal)[:, None]
        relative_noise = (ctx.variance / ctx.gain_power).log().clamp(-16., 4.)[:, None] / 8.
        edit = self.head(ctx.proposal, self.head.spectrum(ctx.local), self.head.spectrum(ctx.observed),
                         ctx.innovation / ctx.gain_power, scale, relative_noise)
        corrected = reused_map(action, ctx.proposal + edit, ctx.current, ctx.variance, ctx.innovation)
        size = rms(ctx.reference)
        proposed = cap_output(ctx.reference, size, ctx.alignment * edit)
        solved = cap_output(ctx.reference, size, ctx.alignment * (corrected - ctx.final))
        return proposed, solved

    def forward(self, native):
        validate_native_iq(native)
        paired = native.ndim == 3
        received = complex_iq(native) if paired else native
        step, final = self.trajectory_end(received)
        physical = step.measurement.scale * final
        local, _ = self.screened.model.packet(received, static_band=True)
        posterior = self.screened.posterior_reference
        strong, other = torch.where(posterior, physical, local), torch.where(posterior, local, physical)
        ctx, valid = self.context(received, strong, other, step, final)
        _, output = self.render(ctx, step.measurement.action)
        if not bool(valid & output.isfinite().all()):
            raise FloatingPointError('Invalid native final-prior restoration')
        return pair(output) if paired else output
