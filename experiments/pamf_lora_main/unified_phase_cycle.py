"""Average relative restoration updates across four native I/Q phase coordinates."""

import torch
from torch import nn

from experiments.pamf_lora_main.unified_inherited_fusion import rms
from experiments.pamf_lora_main.unified_native_engine import validate_native_iq
from experiments.pamf_restoration.models import complex_iq, pair


READOUTS = ('phase_consensus', 'matched_nominal')
PHASES = (0, 90, 180, 270)


def phase_views(raw):
    return torch.stack((raw, 1j * raw, -raw, -1j * raw))


def undo_phases(rotated):
    first, quarter, half, three_quarters = rotated.unbind(0)
    return torch.stack((first, -1j * quarter, -half, 1j * three_quarters))


def amplitude(iq):
    return iq.abs().square().mean(-1, keepdim=True).sqrt()


def combine(reference, aligned):
    """Compare phase-consistent edits to nominal edits at the same measured RMS."""
    nominal = aligned[0]
    average = aligned.mean(0)
    nominal_rms, average_rms = amplitude(nominal), amplitude(average)
    orbit_rms = aligned.abs().square().mean((0, 2)).sqrt().unsqueeze(-1)
    has_direction = nominal_rms > 1.e-20
    matched = (nominal / nominal_rms.clamp_min(1.e-20)) * average_rms
    # With no nominal direction, both readouts use the same phase-consistent edit.
    matched = torch.where(has_direction, matched, average)
    projected, control = reference + average, reference + matched
    scale = rms(reference)
    projected_rms, control_rms = amplitude(projected-reference), amplitude(control-reference)
    valid = ((projected_rms - control_rms).abs() <= 1.e-6 * scale).all()
    stats = torch.cat((nominal_rms / scale, projected_rms / scale, orbit_rms / scale,
                       (average_rms / orbit_rms.clamp_min(1.e-20)).clamp_max(1.),
                       has_direction.to(scale.dtype)), dim=-1)
    return projected, control, stats, valid & stats.isfinite().all()


class NativePhaseCycle(nn.Module):
    """Keep the original strong path, projecting only the relative half-strength edit."""

    def __init__(self, strong, half_strength):
        super().__init__()
        self.strong = strong.eval().requires_grad_(False)
        self.half_strength = half_strength.eval().requires_grad_(False)

    def relative_edits(self, raw):
        full_waves, edits, checks = [], [], []
        # Keep the reference batch size so all coordinates use the same numeric path.
        for view in phase_views(raw).unbind(0):
            full, full_valid = self.strong.selected(view)
            half, half_valid = self.half_strength.selected(view)
            full_waves.append(full)
            edits.append(half - full)
            checks.append(full_valid & half_valid)
        return full_waves[0], undo_phases(torch.stack(edits)), torch.stack(checks).all()

    def readouts(self, raw, reference=None):
        full, aligned, valid = self.relative_edits(raw)
        consensus, matched, stats, matched_valid = combine(full if reference is None else reference, aligned)
        valid = valid & matched_valid & consensus.isfinite().all() & matched.isfinite().all()
        return consensus, matched, stats, valid

    def forward(self, received, *, matched_nominal=False):
        validate_native_iq(received)
        paired = received.ndim == 3
        consensus, matched, _, valid = self.readouts(complex_iq(received) if paired else received)
        if not bool(valid):
            raise FloatingPointError('Invalid native phase-cycle restoration')
        result = matched if matched_nominal else consensus
        return pair(result) if paired else result
