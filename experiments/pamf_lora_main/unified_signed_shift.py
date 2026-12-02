"""Choose a signed amount of frozen shift correction using only native IQ."""

import torch
from torch import nn

from experiments.pamf_lora_main.unified_inherited_fusion import rms
from experiments.pamf_lora_main.unified_native_engine import validate_native_iq
from experiments.pamf_lora_main.unified_observable_repair import align_unit
from experiments.pamf_restoration.models import complex_iq, pair


SEGMENTS = 8
HARM_COST = 1.5


def action_features(received, reference, alternate, proposal):
    scale = rms(reference)
    anchor = reference / scale
    raw = align_unit(received, anchor) - anchor
    other = align_unit(alternate, anchor) - anchor
    edit = (proposal - reference) / scale
    power = [anchor.abs().square(), raw.abs().square(), other.abs().square(),
             (32. * edit).abs().square(), (raw - other).abs().square()]
    correlations = [32. * edit * value.conj() for value in (anchor, raw, other)]
    correlations.append(raw * other.conj())
    bands = torch.stack((*power, *(part for z in correlations for part in (z.real, z.imag))), dim=1)
    bands = bands.unflatten(-1, (SEGMENTS, -1)).mean(-1)
    return bands.sign() * bands.abs().log1p()


def signed_utility(logits):
    probabilities = logits.sigmoid()
    return probabilities[..., 0] - HARM_COST * probabilities[..., 1]


def choose_dose(utility, threshold, *, positive_only=False):
    if positive_only:
        return (utility[:, 1] > threshold).to(utility.dtype)
    score, position = utility.max(-1)
    return (2. * position.to(utility.dtype) - 1.) * (score > threshold)


class SignedShiftHead(nn.Module):
    """Estimate both actual repair and harm probabilities in each direction."""

    def __init__(self):
        super().__init__()
        self.context = nn.Sequential(nn.Conv1d(13, 24, 3, padding=1), nn.SiLU(),
                                     nn.Conv1d(24, 24, 3, padding=1), nn.SiLU())
        self.events = nn.Linear(48, 4)

    def forward(self, features):
        local = self.context(features)
        pooled = torch.cat((local.mean(-1), local.amax(-1)), dim=-1)
        return self.events(pooled).unflatten(-1, (2, 2))


class NativeSignedShift(nn.Module):
    """Keep the native strong branch at zero dose and preserve its sample grid."""

    def __init__(self, consensus):
        super().__init__()
        self.consensus = consensus.eval().requires_grad_(False)
        self.head = SignedShiftHead()
        self.register_buffer('thresholds', torch.ones(2))

    def cached_readouts(self, received, reference, alternate):
        proposal, _, valid = self.consensus.cached_readouts(received, reference, alternate)
        features = action_features(received, reference, alternate, proposal)
        utility = signed_utility(self.head(features))
        signed = choose_dose(utility, self.thresholds[0])
        positive = choose_dose(utility, self.thresholds[1], positive_only=True)
        delta = proposal - reference
        return (reference + signed[:, None] * delta, reference + positive[:, None] * delta,
                valid & utility.isfinite().all())

    def forward(self, received):
        validate_native_iq(received)
        paired = received.ndim == 3
        raw = complex_iq(received) if paired else received
        branches, valid = self.consensus.strong.model.accelerated_branches(raw)
        posterior = self.consensus.strong.posterior_reference
        reference = torch.where(posterior, branches.posterior, branches.local)
        alternate = torch.where(posterior, branches.local, branches.posterior)
        restored, _, okay = self.cached_readouts(raw, reference, alternate)
        if not bool(valid & okay):
            raise FloatingPointError('Invalid signed sample-grid correction')
        return pair(restored) if paired else restored
