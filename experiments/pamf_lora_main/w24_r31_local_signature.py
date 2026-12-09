"""Local signed RF statistics as an editable native LoRa direction space."""

from pathlib import Path
from typing import NamedTuple

import torch
from torch import nn

from .w24_observation_residual import CHIRP_POINTS
from .w24_r31_aperture_complement import packet_norm
from .w24_r31_direction_metric import DIRECTION_METRIC_ARMS, WAVE_ARM, starting_state
from .w24_r31_fixed_dose import inner_real, redirect_edit, redirect_increment
from .w24_r31_native_transfer import native_budget


LOCAL_SIGNATURE_ARM = 'native_local_signature_mix'
LOCAL_SIGNATURE_RUN = '20261209-phase1-lora-dura-r31-local-signature-mix-s2026120773-r01'
LOCAL_SIGNATURE_MODES = ('nominal', 'r188_first_matched', 'r191_matched', 'r191_native',
                         'learned_structure', 'learned_complement')
PHYSICAL_DIRECTION_ARM = 'native_physical_direction'
PHYSICAL_DIRECTION_RUN = '20261209-phase1-lora-dura-r31-physical-direction-s2026120773-r03'
PHYSICAL_DIRECTION_MODES = ('nominal', 'r188_first_matched', 'local_full', 'local_half')
TILE = 64
LAGS = (1, 4, 16)


def real_projection(rows, wave):
    return (rows * inner_real(rows, wave[:, None])).sum(1)


def correlation_rows(wave, lag, *, image=False):
    """Real and imaginary gradients of a centered lag moment in one tile."""
    wave = wave - wave.mean(-1, keepdim=True)
    early = wave[..., :-lag]
    late = wave[..., lag:]
    if image:
        early, late = early.conj(), late.conj()
    padding = torch.zeros_like(wave[..., :lag])
    left = torch.cat((late, padding), dim=-1)
    right = torch.cat((padding, early), dim=-1)
    real = left + right
    imaginary = 1j * (right + left if image else right - left)
    return tuple(row - row.mean(-1, keepdim=True) for row in (real, imaginary))


class SignatureSpace(NamedTuple):
    rows: torch.Tensor
    gain: torch.Tensor

    @staticmethod
    def tile_project(rows, wave):
        batch, chirps, tiles, count, width = rows.shape
        packed = wave.reshape(batch * chirps * tiles, width)
        projection = real_projection(rows.reshape(-1, count, width), packed)
        return projection.reshape(batch, chirps, CHIRP_POINTS)

    def project(self, wave):
        # Remove only the gain directions contained within the tile space.
        # The result remains a member of both the local space and the cap's
        # chirp-shape subspace, including during component exchange.
        projected = self.tile_project(self.rows, wave)
        gain = real_projection(self.gain, projected.flatten(0, 1))
        return (projected - gain.reshape_as(projected)).flatten(-2)

    def rank(self):
        tile_rank = (self.rows.abs().square().sum(-1) > .5).sum(dim=(1, 2, 3))
        gain_rank = (self.gain.abs().square().sum(-1) > .5).reshape(len(self.rows), -1).sum(-1)
        return tile_rank - gain_rank


def signature_rows(reference, carrier, *, delayed):
    """Build the ordered, signed local envelope, phase and delayed RF rows."""
    frame = carrier.unflatten(-1, (-1, TILE))
    aligned = reference.reshape_as(frame) * frame.conj()
    slope = torch.linspace(-1., 1., TILE, device=reference.device, dtype=reference.real.dtype)
    entries = (aligned, 1j * aligned, aligned * slope, 1j * aligned * slope)
    if delayed:
        entries += tuple(row for lag in LAGS for row in correlation_rows(aligned, lag))
        entries += correlation_rows(aligned, 4, image=True)
    return torch.stack(entries, dim=-2) * frame.unsqueeze(-2)


def signature_space(reference, carrier, base, *, delayed):
    from .w24_r31_sensitive_oracle import orthonormal_rows

    native = signature_rows(reference, carrier, delayed=delayed)
    rows = orthonormal_rows(native.flatten(0, 2)).reshape_as(native)
    gain_sources = [SignatureSpace.tile_project(rows, value) for value in (base, 1j * base)]
    gain = orthonormal_rows(torch.stack(gain_sources, dim=2).flatten(0, 1))
    return SignatureSpace(rows, gain)


def exchange_space(space, inside, outside, center, radius):
    """Keep one feasible local projection and the other donor's remaining direction."""
    selected = space.project(inside)
    projected_center = space.project(center)
    remaining = (radius.square() - packet_norm(projected_center + selected).square()).clamp_min(0.).sqrt()
    complement = outside - space.project(outside)
    constrained = redirect_increment(complement, inside - selected, center - projected_center, remaining)
    return selected + constrained


def readout(space, legacy, learned, inputs, origin):
    _, _, _, old, radius, active = inputs
    center = old + origin
    mixed = tuple(exchange_space(space, inside - origin, outside - origin, center, radius)
                  for inside, outside in ((learned, legacy), (legacy, learned)))
    return tuple(torch.where(active[:, None], origin + edit, legacy) for edit in mixed)


def local_refinement(space, legacy, delta, inputs, nominal, origin, *, fraction):
    """Revise the physical component while retaining the nominal complement direction."""
    _, _, base, old, radius, active = inputs
    center = old + origin
    change = fraction * space.project(delta)
    desired = legacy - origin + change
    candidate = redirect_edit(desired, origin, nominal, base, old, radius, active)
    edit = origin + exchange_space(space, candidate - origin, legacy - origin, center, radius)
    # An unchanged existing endpoint can sit on the budget boundary. Preserve
    # it exactly while keeping the constrained direction's gradient at zero.
    unchanged = change.abs().amax(dim=-1, keepdim=True) == 0.
    edit = torch.where(unchanged, legacy + (edit - edit.detach()), edit)
    return torch.where(active[:, None], edit, legacy)


class FrozenLocalSignature(nn.Module):
    def __init__(self, wave):
        super().__init__()
        self.wave = wave

    def forward(self, *terms):
        observed, _, anchor, removed, active = terms
        controls = self.wave.parent.parent(*terms)
        base = controls[-2]
        old, radius = native_budget(base, anchor, removed)
        inputs = observed, anchor, base, old, radius, active
        nominal = self.wave.parent.head.details(*inputs)
        start = starting_state(self.wave.head.prior, inputs, nominal.edit, nominal.origin)
        outputs = self.wave.head.refinement(inputs, nominal.edit, nominal.origin, start)
        space = signature_space(base + start.legacy, start.carrier, base, delayed=True)
        mixed = readout(space, outputs[1], outputs[2], inputs, nominal.origin)
        return (*controls, *(base + edit for edit in (*outputs, *mixed)))


def frozen_local_signature(rt, contract):
    from .w24_r31_direction_metric_fit import frozen_refinement

    wave_root = Path(rt['wave_root'])
    if wave_root.name != DIRECTION_METRIC_ARMS[WAVE_ARM]:
        raise ValueError('Local signature mixing requires the frozen registered R191')
    wave = frozen_refinement(dict(rt, run_root=str(wave_root), r31_native_transfer=WAVE_ARM), contract)
    return FrozenLocalSignature(wave).eval().requires_grad_(False)
