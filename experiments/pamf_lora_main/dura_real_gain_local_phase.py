"""Relative-phase supervision and native IQ refinement with a frozen recovery anchor."""

import torch

from experiments.pamf_lora_main.dura_real_gain_source_dual_stage import SourceDualStage


TILES = 8
LOCAL_EDIT_LIMIT = .22


def split_tiles(signal):
    return signal.unflatten(-1, (TILES, -1))


def unit_rotation(inner):
    magnitude = inner.abs()
    return torch.where(magnitude > 1e-10, inner / magnitude.clamp_min(1e-10), torch.ones_like(inner))


def local_phase_match(signal, anchor):
    waves, reference = split_tiles(signal), split_tiles(anchor)
    inner = (waves.conj() * reference).sum(-1, keepdim=True)
    return (waves * unit_rotation(inner)).flatten(-2)


def limited_tiles(edit, reference):
    budget = LOCAL_EDIT_LIMIT * reference.norm(dim=-1, keepdim=True)
    return edit * (budget / edit.norm(dim=-1, keepdim=True).clamp_min(1e-10)).clamp_max(1.)


def project_local_edit(displacement, anchor, *, preserve_phase):
    base = split_tiles(anchor)
    edit = limited_tiles(split_tiles(displacement), base)
    if preserve_phase:
        updated = (base + edit).flatten(-2)
        edit = split_tiles(local_phase_match(updated, anchor)) - base
    return limited_tiles(edit, base).flatten(-2)


def aligned_source_error(recovered, clean, anchor):
    """Align the clean reference in each source tile and downweight weak correspondence."""
    with torch.no_grad():
        clean_tiles, base_tiles = split_tiles(clean), split_tiles(anchor[:2])
        inner = (clean_tiles.conj() * base_tiles).sum(-1, keepdim=True)
        power = clean_tiles.abs().square().sum(-1, keepdim=True)
        estimated_power = base_tiles.abs().square().sum(-1, keepdim=True)
        coherence_sq = inner.abs().square() / (power * estimated_power).clamp_min(1e-12)
        reference = clean_tiles * unit_rotation(inner)
    error = (split_tiles(recovered[:2]) - reference).abs().square()
    total_power = clean.abs().square().sum(-1).clamp_min(1e-7)
    return (error * coherence_sq.clamp_max(1.)).sum(dim=(-1, -2)) / total_power


class LocalPhaseStages(SourceDualStage):
    """Train two new priors around the legal frozen native dual-stage output."""

    def __init__(self, source, parent):
        super().__init__(source)
        self.parent = parent.requires_grad_(False).eval()

    @torch.no_grad()
    def observe(self, raw):
        context, action = super().observe(raw)
        parent = self.parent.refine(context, action)[1]
        return context._replace(anchor=parent), action

    def refine(self, context, action, *, spectral=True, preserve_phase=True):
        def project(displacement, anchor):
            return project_local_edit(displacement, anchor, preserve_phase=preserve_phase)

        return super().refine(context, action, spectral=spectral, project_edit=project)
