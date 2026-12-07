"""Protect the predicted receive signal from learned observation edits."""

import torch
from torch import nn
from torch.nn import functional as F


MODES = ("projected", "matched_rms")
WINDOW = 64


class ObservationSignalGuard(nn.Module):
    """Project in overlapping short windows, or match that edit's RMS."""

    def __init__(self, mode):
        super().__init__()
        if mode not in MODES:
            raise ValueError("Expected projected or matched-RMS observation editing")
        self.mode = mode
        self.register_buffer("window", torch.hann_window(WINDOW).sqrt(), persistent=False)

    def forward(self, edit, signal):
        hop = WINDOW // 2
        length = edit.shape[-1]
        tail = (-length) % hop

        def analysis(value):
            return F.pad(value, (hop, hop + tail)).unfold(-1, WINDOW, hop) * self.window

        basis = analysis(signal.detach())
        local_edit = analysis(edit)
        energy = basis.abs().square().sum(dim=-1, keepdim=True)
        dot = (basis.conj() * local_edit).sum(dim=-1, keepdim=True)
        orthogonal = (local_edit - basis * (dot / energy.clamp_min(1e-8))) * self.window
        # At 50 percent overlap, the paired Hann windows sum to one on the native aperture.
        guarded = (orthogonal[:, :-1, hop:] + orthogonal[:, 1:, :hop]).flatten(1)[:, :length]
        if self.mode == "projected":
            return guarded
        source_norm = torch.linalg.vector_norm(edit, dim=-1, keepdim=True)
        target_norm = torch.linalg.vector_norm(guarded, dim=-1, keepdim=True)
        nonzero = source_norm > 0.
        safe_norm = torch.where(nonzero, source_norm, 1.)
        # Keep an identity gradient at zero so the zero-initialized estimator can start learning.
        factor = torch.where(nonzero, (target_norm / safe_norm).clamp(max=1.), 1.)
        return edit * factor
