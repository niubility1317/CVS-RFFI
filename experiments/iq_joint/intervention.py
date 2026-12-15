"""Training-only counterfactual losses for the original single-packet C3 restorer."""
import numpy as np
import torch
from torch.nn import functional as F
import bindings as b
from dual import Dual
from fit import guide
from iq_inverse import power
from measurement import physical_loss

RUN = "20261215-phase1-iq-counterfactual-wisig-lora-m8-r12"
ARMS = ("E1", "E2", "E3", "E4")
SEED = 2026121561
STEPS = 4000


def pair_views(bank, mates, nL, rng, half, side):
    """Alternate independent scenes of the same packet. Preserve the original mate order."""
    count = half // 2
    a = np.concatenate((rng.integers(nL, size=count//4),
                        rng.integers(nL, len(bank), size=count-count//4)))
    selected = np.r_[a, mates[a]]
    data = bank[selected]
    ids = np.repeat(selected, 2)
    x = np.repeat(data[:, 0], 2, axis=0)
    y = data[:, 1::2].copy().reshape(len(ids), -1)
    s = data[:, 2::2].copy().reshape(len(ids), -1)
    # Keep clean probability .15 per slot without constructing clean/clean pairs.
    u = np.tile(rng.random(count), 2)
    mask = np.stack((u < .15, (u >= .15) & (u < .30)), axis=1).reshape(-1)
    y[mask], s[mask] = x[mask], x[mask]
    tx = b.tensor(x)
    timing = torch.tensor(((~mask) & (side == "wisig")).astype(int).tolist(),
                          device=tx.device, dtype=torch.long)
    return ids, tx, b.tensor(y), b.tensor(s), timing


class Intervened(Dual):
    def __init__(self, arm):
        if arm not in ARMS:
            raise ValueError(arm)
        super().__init__("C3")

    def training_parts(self, y):
        z0, denoised, timing = self.base.recover(y, True, "", self.repeat)
        d1, d2 = self.context.components(y, z0, timing)
        return z0 + d1 + d2, denoised, timing, (z0, z0 + d1, z0 + d2)


def physical_regret(full, alternatives, target):
    """Only penalize a full correction that worsens a local reference error."""
    def error(z):
        return power(z - target).reshape(len(full), -1, 16).mean(-1)
    actual = error(full)
    with torch.no_grad():
        best = torch.stack([error(z) for z in alternatives]).amin(0)
        scale = actual.detach() + best + .02
    penalty = F.relu(actual - best) / scale
    return penalty.view(-1, 2, penalty.size(1)).amax(1).mean()


def identity_regret(pred, alternative_logits, label, keep):
    """Match or exceed the best detached counterfactual that retained the clean decision."""
    with torch.no_grad():
        idx = label[None, :, None].expand(len(alternative_logits), -1, 1)
        quality = alternative_logits.log_softmax(-1).gather(-1, idx).squeeze(-1)
        agrees = alternative_logits.argmax(-1) == label[None, :]
        best = quality.masked_fill(~agrees, -torch.inf).amax(0)
        active = keep & agrees.any(0)
    current = pred.log_softmax(1).gather(1, label[:, None]).squeeze(1)
    loss = torch.where(active, F.relu(best - current), 0.)
    return loss.reshape(-1, 2).amax(1).mean()


def intervention_loss(net, arm, ref, project, x, y, s, offset, side, *, feature_penalty=None, measurement_penalty=None):
    full, denoised, timing, counter = net.training_parts(y)
    value = physical_loss(full, denoised, timing, y, x, s, offset)
    with torch.no_grad():
        ground = project(x)
        teacher, h0 = b.forward(ref, ground, side)
        conf, label = teacher.softmax(1).max(1)
        keep = conf >= .95
    features = project(full)
    pred, h = b.forward(ref, features, side)
    value = value + .26 * guide(pred, h, teacher, h0) + .08 * (
        F.cross_entropy(pred, label, reduction="none") * keep).mean()
    value = value + .10 * F.smooth_l1_loss(features, ground)
    if measurement_penalty is not None:
        value = value + measurement_penalty(denoised,y,s)
    if feature_penalty is not None:
        value = value + .12 * feature_penalty(h,h0)
    if arm in ("E2", "E4"):
        target = torch.where(offset[:, None].bool(), x, s)
        value = value + .10 * physical_regret(full, counter, target)
    if arm in ("E3", "E4"):
        with torch.no_grad():
            logits, _ = b.forward(ref, project(torch.cat((y, *counter))), side)
            alternatives = logits.reshape(4, len(y), -1)
        value = value + .12 * identity_regret(pred, alternatives, label, keep)
    return value, keep


def transition_summary(masks):
    """Aggregate source predictions across the same held packets, without TX labels."""
    full = masks["full"]
    stats = {}
    for omitted in ("raw", "context", "primary", "secondary"):
        previous = masks[omitted]
        gain = full & ~previous
        loss = ~full & previous
        stats[omitted] = dict(regained=int(gain.sum()), lost=int(loss.sum()),
                              bidirectional=int((gain.any(0) & loss.any(0)).sum()),
                              harmed_packets=int(loss.any(0).sum()),
                              helped_packets=int(gain.any(0).sum()))
    return stats


def block_summary(changes):
    """One positive entry means adding that contribution reduced local error."""
    gain, loss = changes > 0, changes < 0
    return dict(block_positions=changes[0].numel(), observations=changes.numel(),
                improved=int(gain.sum()), worsened=int(loss.sum()),
                inconsistent=int((gain.any(0) & loss.any(0)).sum()),
                worsened_all_views=int(loss.all(0).sum()))
