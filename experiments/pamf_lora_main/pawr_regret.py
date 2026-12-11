"""Learn whether an alternative improves a packet over its IQ-selected recovery."""

import torch
from torch import nn
from torch.nn import functional as F

from . import pawr_branch_selection as branch
from . import pawr_identity_route as identity


NAMES = ("anchor", "alternate", "amplitude003", "amplitude006")
HEADS = ("signed", "risk")
MODES = ("signed", "risk", "risk_full", "risk_amplitude")


def amplitude_edits(anchor, alternate, received):
    """Transfer a small, capped part of the other branch's envelope."""
    width = 9 if received.shape[-1] == 256 else 65
    local = F.avg_pool1d(
        torch.stack((anchor, alternate), 1).abs().square(),
        width, stride=1, padding=width // 2, count_include_pad=False,
    )
    rms = branch.power(received).clamp_min(1e-8).sqrt()
    floor = .025 * rms[:, None].square()
    ratio = ((local[:, 1] + floor) / (local[:, 0] + floor)).sqrt()
    edit = anchor * (ratio - 1.).clamp(-.025, .025)
    dose = branch.power(edit).clamp_min(1e-16).sqrt() / rms
    return tuple(anchor + edit * (level / dose).clamp_max(1.)[:, None] for level in (.003, .006))


def proposals(received, endpoints, middle, selector):
    old_features, _, _ = branch.evidence(received, endpoints, middle)
    cost = selector(old_features)
    index = identity.minimum(cost, endpoints)
    anchor = branch.selected_iq(endpoints, index)
    alternate = branch.selected_iq(endpoints, 1-index)
    anchor_mid = branch.selected_iq(middle, index)
    alternate_mid = branch.selected_iq(middle, 1-index)
    amp3, amp6 = amplitude_edits(anchor, alternate, received)
    candidates = torch.stack((anchor, alternate, amp3, amp6), dim=1)
    corrections = candidates[:, 1:]
    bs, count, length = corrections.shape
    pair = torch.stack((anchor[:, None].expand_as(corrections), corrections), 2).flatten(0, 1)
    candidate_mids = torch.stack((alternate_mid, anchor_mid, anchor_mid), 1)
    mids = torch.stack((anchor_mid[:, None].expand_as(corrections), candidate_mids), 2).flatten(0, 1)
    observation = received[:, None].expand(bs, count, length).flatten(0, 1)
    f, _, _ = branch.evidence(observation, pair, mids)
    f = f.unflatten(0, (bs, count))
    # Every alternative is compared with the same, IQ-selected anchor.
    features = torch.cat((f[:, :, 0], f[:, :, 1] - f[:, :, 0]), 2)
    return candidates, features, index, (cost[:, 0] - cost[:, 1]).abs()


class Utility(nn.Module):
    def __init__(self, outputs):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(2 * branch.FEATURES, 32, 5, padding=2), nn.SiLU(),
            nn.Conv1d(32, 32, 3, padding=1), nn.SiLU(),
        )
        self.attention = nn.Conv1d(32, 1, 1)
        self.readout = nn.Sequential(nn.Linear(96, 32), nn.SiLU(), nn.Linear(32, outputs))

    def forward(self, features):
        z = self.encoder(features.flatten(0, 1))
        attended = (z * self.attention(z).softmax(-1)).sum(-1)
        pooled = torch.cat((attended, z.mean(-1), z.amax(-1)), dim=1)
        return self.readout(pooled).unflatten(0, features.shape[:2])


def teacher_payoff(clean_logits, candidate_logits):
    target = clean_logits.argmax(-1)
    hit = candidate_logits.argmax(-1) == target[:, None]
    change = hit[:, 1:].long() - hit[:, :1].long()
    top = clean_logits.topk(2).values
    gap = top[:, 0] - top[:, 1]
    return change, .20 + .80 * gap / (gap + 2.)


def loss(model, mode, x, change, confidence):
    output = model(x)
    if mode == "signed":
        error = (output.squeeze(-1).tanh() - change.float()).square()
    else:
        error = F.cross_entropy(output.flatten(0, 1), (change+1).flatten(), reduction="none")
        error = error.reshape_as(change)
    return (error.mean(-1) * confidence).sum() / confidence.sum()


def utilities(models, features):
    signed = models[0](features).squeeze(-1).tanh()
    risk = models[1](features).softmax(-1)
    return signed, risk[..., 2] - 1.25 * risk[..., 0]


def actions_from_scores(scores):
    signed, risk = scores
    return (signed, risk, risk[:, :1], risk[:, 1:])


def select(scores, cutoffs):
    result = []
    for value, cutoff, offset in zip(actions_from_scores(scores), cutoffs, (1, 1, 1, 2), strict=True):
        best, ix = value.max(dim=1)
        result.append(torch.where(best > cutoff, ix+offset, 0))
    return torch.stack(result, 1)


class AdaptiveRecovery(nn.Module):
    """The frozen parent chooses an anchor from the two executed paths."""
    def __init__(self, paths, selector, models, cutoffs, mode):
        super().__init__()
        self.paths = paths
        self.selector = selector
        self.models = nn.ModuleList(models)
        self.register_buffer("cutoffs", torch.as_tensor(cutoffs, dtype=torch.float32))
        self.mode = MODES.index(mode)

    def forward(self, received):
        endpoints, mids = self.paths(received)
        c, f, _, _ = proposals(received, endpoints, mids, self.selector)
        indices = select(utilities(self.models, f), self.cutoffs)
        return branch.selected_iq(c, indices[:, self.mode])
