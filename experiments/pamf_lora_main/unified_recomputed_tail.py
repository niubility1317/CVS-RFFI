"""Estimate the terminal amplitude edit from the updated refinement waveform."""

import torch

from experiments.pamf_lora_main.unified_inherited_fusion import rms
from experiments.pamf_lora_main.unified_refinement_tail import RefinementTail
from experiments.pamf_lora_main.unified_stage_tail_cascade import terminal_gain


MATCH_TOLERANCE = 1.e-6


def amplitude(iq):
    return iq.abs().square().mean(-1, keepdim=True).sqrt()


def equal_dose(refined, new, transported):
    """Reduce both edits to the smaller RMS, preserving positive real gains."""
    fresh_edit, original_edit = new - refined, transported - refined
    fresh_norm, original_norm = amplitude(fresh_edit), amplitude(original_edit)
    shared = torch.minimum(fresh_norm, original_norm)
    fresh = refined + fresh_edit * (shared/fresh_norm.clamp_min(1.e-20))
    original = refined + original_edit * (shared/original_norm.clamp_min(1.e-20))
    result = torch.cat((fresh_norm, original_norm, shared), dim=-1) / rms(refined)
    difference = (amplitude(fresh-refined) - amplitude(original-refined)).abs()
    valid = ((difference <= MATCH_TOLERANCE * rms(refined)).all() & result.isfinite().all()
             & fresh.isfinite().all() & original.isfinite().all())
    return fresh, original, result, valid


class RecomputedRefinementTail(RefinementTail):
    """Recompute only the late edit. The deployable output uses one terminal call."""

    def recomputed(self, received, refined, alternate):
        tail = self.terminal_wave(received, refined, alternate)
        return refined * (1. + terminal_gain(refined, tail))

    def readouts(self, received, reference, alternate):
        refined, valid = self.refinement.selected(received)
        new = self.recomputed(received, refined, alternate)
        old = self.terminal_wave(received, reference, alternate)
        transported = refined * (1. + terminal_gain(reference, old))
        fresh, original, stats, matched = equal_dose(refined, new, transported)
        return new, fresh, original, stats, valid & matched & new.isfinite().all()

    def forward(self, received, reference, alternate):
        refined, valid = self.refinement.selected(received)
        output = self.recomputed(received, refined, alternate)
        if not bool(valid & output.isfinite().all()):
            raise FloatingPointError('Invalid recomputed terminal restoration')
        return output
