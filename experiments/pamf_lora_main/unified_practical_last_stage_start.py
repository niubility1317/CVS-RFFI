"""Recompute the last native posterior from two independent refinement starting states."""

from typing import NamedTuple

import torch
from torch import nn

from experiments.pamf_action_restore.models import SCALE
from experiments.pamf_lora_main.unified_inherited_fusion import rms
from experiments.pamf_lora_main.unified_native_engine import validate_native_iq
from experiments.pamf_r46_cuda_graph.program import StaticAction
from experiments.pamf_r65_inference.program import reused_map
from experiments.pamf_restoration.models import complex_iq, pair, zero_output


ARMS = ('prior_context', 'cg_initial', 'both', 'learned_shares')
DIAGNOSTICS = ('coarse_map_wave', 'bypass_physical_wave')
READOUTS = (*DIAGNOSTICS, *ARMS)
EDIT_LIMIT = .08


class LastStageContext(NamedTuple):
    strong: torch.Tensor
    observed: torch.Tensor
    center: torch.Tensor
    original_start: torch.Tensor
    coarse_start: torch.Tensor
    original_prior: torch.Tensor
    original_adjoint: torch.Tensor
    coarse_adjoint: torch.Tensor
    original_end: torch.Tensor
    variance: torch.Tensor
    scale: torch.Tensor
    alignment: torch.Tensor
    features: torch.Tensor
    kernel: torch.Tensor
    main: torch.Tensor
    image: torch.Tensor

    def action(self):
        return StaticAction(self.kernel, self.main, self.image)


def measured_alignment(left, right):
    return ((left / rms(left)) * (right / rms(right)).conj()).mean(-1, keepdim=True)


def context_features(observed, strong, other, original, coarse, old_error, new_error, variance):
    received_scale = rms(observed)
    old_error_level = (rms(old_error) / received_scale).log1p()
    new_error_level = (rms(new_error) / received_scale).log1p()
    move = (rms(coarse-original) / rms(original)).log1p()
    original_overlap = measured_alignment(original, coarse)
    branch_overlap = measured_alignment(strong, other)
    return torch.cat((old_error_level, new_error_level, move, original_overlap.real, original_overlap.abs(),
                      branch_overlap.real, branch_overlap.abs(), variance.log() / 8.), dim=1).clamp(-8., 8.)


def transfer_edit(context, final):
    """Carry the change relative to the original physical end onto the intact strong branch."""
    change = context.alignment * (final - context.original_end)
    allowed = EDIT_LIMIT * rms(context.strong)
    return context.strong + change * (allowed / rms(change)).clamp_max(1.)


class NativeLastStageStart(nn.Module):
    """Keep the old prior center and channel action while changing the state read by the last stage."""

    def __init__(self, backbone, anchor):
        super().__init__()
        if anchor not in (1, 2) or len(backbone.physical.priors) != 3:
            raise ValueError('Expected the source-fixed native real-gain and three-stage physical branches')
        self.packet = backbone.packet.eval().requires_grad_(False)
        self.physical = backbone.physical.eval().requires_grad_(False)
        self.register_buffer('use_local', torch.tensor(anchor == 1))
        self.head = nn.Sequential(nn.Linear(8, 24), nn.SiLU(), nn.Linear(24, 24), nn.SiLU(),
                                  zero_output(nn.Linear(24, 2)))

    def read_start(self, raw):
        frame = self.physical.prepare_coarse(raw)
        old = self.physical.solve_prepared(frame, reuse_innovation=True, return_last_step=True)
        m = old.measurement
        end = reused_map(m.action, old.proposal, old.current, m.sigma[:, None], old.backprojected)
        return frame, old, end

    def make_context(self, frame, old, end, strong, other):
        m = old.measurement
        action = m.action
        variance = m.sigma[:, None]
        center = complex_iq(frame.coarse)
        center_adjoint = action.adjoint(m.normalized - action(center))
        coarse = reused_map(action, center, center, variance, center_adjoint)
        error = m.normalized - action(coarse)
        adjoint = action.adjoint(error)
        features = context_features(m.normalized, strong, other, old.current, coarse, old.residual, error, variance)
        direction = measured_alignment(strong, end)
        phase = torch.where(direction.abs() > 1.e-6, direction / direction.abs().clamp_min(1.e-6), 1.)
        alignment = phase * rms(strong) / rms(end)
        context = LastStageContext(strong, m.normalized, center, old.current, coarse, old.proposal,
                                   old.backprojected, adjoint, end, variance, m.scale, alignment,
                                   features, action.kernel, action.main, action.image)
        valid = old.valid & coarse.isfinite().all() & end.isfinite().all() & features.isfinite().all()
        return context, valid

    @torch.no_grad()
    def prepare_cached(self, raw, strong, other):
        return self.make_context(*self.read_start(raw), strong, other)

    @torch.no_grad()
    def prepare(self, raw):
        frame, old, end = self.read_start(raw)
        posterior = old.measurement.scale * end
        local, _ = self.packet(raw, static_band=True)
        strong = torch.where(self.use_local, local, posterior)
        other = torch.where(self.use_local, posterior, local)
        return self.make_context(frame, old, end, strong, other)

    def prior_at(self, context, current, adjoint):
        innovation = pair(adjoint)
        innovation = innovation / (innovation.square().mean((1, 2), keepdim=True) + 1.e-6).sqrt()
        noise = (context.variance.log().clamp(-16., 4.) / 8.)[:, None, :].expand(-1, 1, current.shape[-1])
        center = pair(context.center)
        features = torch.cat((pair(context.observed), center, pair(current), innovation, noise), dim=1)
        return complex_iq(center + SCALE * self.physical.priors[-1](features))

    def shares(self, context):
        return (self.head(context.features) - 2.).sigmoid()

    def learned_final(self, context, shares, action):
        prior_share, cg_share = shares.split(1, dim=1)
        delta = context.coarse_start - context.original_start
        adjoint_delta = context.coarse_adjoint - context.original_adjoint
        prior_start = context.original_start + prior_share * delta
        prior = self.prior_at(context, prior_start, context.original_adjoint + prior_share * adjoint_delta)
        initial = context.original_start + cg_share * delta
        return reused_map(action, prior, initial, context.variance, context.original_adjoint + cg_share * adjoint_delta)

    def learned(self, context):
        return transfer_edit(context, self.learned_final(context, self.shares(context), context.action()))

    def readouts(self, context):
        action = context.action()
        alt_prior = self.prior_at(context, context.coarse_start, context.coarse_adjoint)
        def solve(prior, current, adjoint):
            return reused_map(action, prior, current, context.variance, adjoint)
        prior_only = solve(alt_prior, context.original_start, context.original_adjoint)
        initial_only = solve(context.original_prior, context.coarse_start, context.coarse_adjoint)
        both = solve(alt_prior, context.coarse_start, context.coarse_adjoint)
        shares = self.shares(context)
        learned = self.learned_final(context, shares, action)
        edits = tuple(transfer_edit(context, value) for value in (prior_only, initial_only, both, learned))
        return (context.scale * context.coarse_start, context.scale * both, *edits), shares

    def forward(self, native):
        validate_native_iq(native)
        paired = native.ndim == 3
        raw = complex_iq(native) if paired else native
        context, valid = self.prepare(raw)
        wave = self.learned(context)
        if not bool(valid & wave.isfinite().all()):
            raise FloatingPointError('Invalid native last-stage initialization')
        return pair(wave) if paired else wave
