"""Tune two native recovery stages while protecting fixed source decisions."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments.pamf_lora_main.unified_native_deep_adaptation import drift
from experiments.pamf_lora_main.unified_native_engine import validate_native_iq
from experiments.pamf_lora_main.unified_teacher_gradient_probe import smooth_margin
from experiments.pamf_restoration.models import complex_iq, pair


class PracticalStageTunedRecovery(nn.Module):
    """Both native branches run under one source-selected reference rule."""

    def __init__(self, backbone, anchor):
        super().__init__()
        if anchor not in (1, 2):
            raise ValueError('Expected a source-selected fixed strong reference')
        self.model = backbone.eval().requires_grad_(False)
        self.anchor = anchor
        self.register_buffer('posterior_reference', torch.tensor(anchor == 2))

    def stage_layers(self):
        if self.anchor == 1:
            packet = self.model.packet
            return (packet.anchor.up[-1], packet.anchor.time_edit, packet.anchor.spectral[-1]), (packet.gain,)
        physical = self.model.physical
        coarse = tuple(layer for core in (physical.coarse.spectral, physical.coarse.temporal)
                       for layer in (core.decode[-1], core.out))
        refinement = tuple(layer for core in physical.priors for layer in (core.decode[-1], core.out))
        return coarse, refinement

    def trainable_stages(self):
        coarse, refinement = self.stage_layers()
        return nn.ModuleList((*coarse, *refinement)).requires_grad_(True)

    def selected(self, raw):
        if self.anchor == 1:
            value, _ = self.model.packet(raw, static_band=True)
            return value, torch.isfinite(value).all()
        value, _, valid = self.model.physical.solve(raw, reuse_innovation=True)
        return value, valid

    def run_native(self, received):
        paired = received.ndim == 3
        raw = complex_iq(received) if paired else received
        both, valid = self.model.accelerated_branches(raw)
        output = torch.where(self.posterior_reference, both.posterior, both.local)
        return (pair(output) if paired else output), valid

    def forward(self, received):
        validate_native_iq(received)
        output, valid = self.run_native(received)
        if not bool(valid):
            raise FloatingPointError('Invalid native tuned restoration')
        return output


def repair_and_keep(scores, logits, labels, confidence, low, restored, reference, clean, clean_reference):
    correct = logits.argmax(-1) == labels[None]
    repeated = labels.expand_as(correct).reshape(-1)
    margin = smooth_margin(scores.flatten(0, 1), repeated).reshape_as(correct)
    base_margin = smooth_margin(logits.flatten(0, 1), repeated).reshape_as(correct)
    weights = (.25 + .75 * confidence[None]) * (1. + .5 * low)
    repairs = weights * ~correct
    safe = weights * correct
    repair = (F.softplus(.5 - margin) * repairs).sum() / repairs.sum().clamp_min(1.e-8)
    margin_loss = (F.relu(base_margin - .05 - margin).square() * safe).sum() / safe.sum().clamp_min(1.e-8)
    stable = (drift(restored, reference) * correct).mean() / .06**2
    preserve = drift(clean, clean_reference).mean() / .04**2
    return repair, margin_loss + .15 * stable + .35 * preserve


def balanced_group_penalty(penalty, weight, groups):
    count = weight.sum(0) @ groups
    group_risk = (penalty * weight).sum(0) @ groups / count.clamp_min(1.e-8)
    present = count > 0
    return .5 * (group_risk.sum() / present.sum().clamp_min(1) + group_risk.amax())


def repair_and_group_keep(scores, logits, labels, confidence, low, restored, reference, clean, clean_reference):
    correct = logits.argmax(-1) == labels[None]
    repeated = labels.expand_as(correct).reshape(-1)
    margin = smooth_margin(scores.flatten(0, 1), repeated).reshape_as(correct)
    base_margin = smooth_margin(logits.flatten(0, 1), repeated).reshape_as(correct)
    weight = (.25 + .75 * confidence[None]) * (1. + .5 * low)
    repairs = weight * ~correct
    repair = (F.softplus(.5 - margin) * repairs).sum() / repairs.sum().clamp_min(1.e-8)
    margin_loss = F.relu(base_margin - .05 - margin).square()
    # Keep a useful gradient near the old class margin, even at the initialization.
    boundary = F.softplus(4. * (base_margin.clamp_max(.5) - margin)) / 4.
    stable = drift(restored, reference) / .06**2
    groups = F.one_hot(labels, scores.shape[-1]).to(dtype=margin.dtype)
    grouped = balanced_group_penalty(margin_loss + .25 * boundary + .15 * stable, weight * correct, groups)
    preserve = drift(clean, clean_reference).mean() / .04**2
    return repair, grouped + .35 * preserve


class LowUrbanGuard:
    """Sample one vulnerable, correctly read source observation per pseudo-class."""

    @torch.no_grad()
    def __init__(self, first, second, fixed_iq, fixed_logits, labels, confidence, low, *, seed):
        index = torch.arange(len(labels), device=labels.device)
        view = low[1].long()
        logits = fixed_logits[view, index]
        self.received = torch.where(low[0, :, None], first, second)
        self.reference = fixed_iq[view, index]
        self.label = labels
        self.margin = smooth_margin(logits, labels)
        eligible = (logits.argmax(1) == labels) & (confidence >= .80)
        self.pools = []
        self.counts = []
        for group in range(logits.shape[1]):
            admitted = torch.nonzero(eligible & (labels == group), as_tuple=True)[0]
            if not len(admitted):
                continue
            order = self.margin[admitted].argsort(stable=True)
            selected = admitted[order[:(len(admitted) + 1) // 2]]
            self.counts.append(len(admitted))
            self.pools.append(np.asarray(selected.cpu().tolist(), dtype=np.int64))
        if not self.pools:
            raise ValueError('Low urban protection requires at least one supported source pseudo-class')
        self.rng = np.random.default_rng(seed)

    def draw_indices(self):
        rows = [int(self.rng.choice(pool)) for pool in self.pools]
        return torch.tensor(rows, device=self.label.device, dtype=torch.long)

    def draw(self):
        index = self.draw_indices()
        return self.received[index], self.reference[index], self.label[index], self.margin[index]

    @staticmethod
    def loss(restored, scores, reference, labels, original):
        margin = smooth_margin(scores, labels)
        fit = F.relu(original - .03 - margin).square()
        boundary = F.softplus(4. * (original.clamp_max(.5) - margin)) / 4.
        penalty = fit + .25 * boundary + .10 * drift(restored, reference) / .06**2
        return .5 * (penalty.mean() + penalty.amax())


def combine_gradients(repair, keep):
    """Project only the repair gradient when it opposes preservation."""
    repair_flat = torch.cat([g.reshape(-1) for g in repair])
    keep_flat = torch.cat([g.reshape(-1) for g in keep])
    inner = torch.dot(repair_flat, keep_flat)
    coefficient = inner.clamp_max(0.) / keep_flat.square().sum().clamp_min(1.e-20)
    updates = tuple(r + (1. - coefficient) * k for r, k in zip(repair, keep, strict=True))
    return updates, inner < 0.
