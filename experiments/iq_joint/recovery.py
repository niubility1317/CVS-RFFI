"""Train C3 with a source-only incentive for recovering confident clean decisions."""
import math
import torch
from torch.nn import functional as F

import bindings as b
from fit import guide
from intervention import Intervened, identity_regret, SEED, STEPS
from iq_inverse import delay
from measurement import physical_loss

RUN = "20261215-phase1-iq-recovery-wisig-lora-m8-r13"
ARMS = ("K1", "K2", "K3", "K4")


class Recovery(Intervened):
    def __init__(self, arm):
        if arm not in ARMS:
            raise ValueError(arm)
        super().__init__("E1")
        self.register_buffer("counts", torch.zeros(6, dtype=torch.long), persistent=False)

    def diagnostics(self):
        fields = ("observations", "confident", "raw_disagree", "signal_recovers",
                  "selected", "active")
        return dict(zip(fields, self.counts.cpu().tolist()))


def align_reference(signal, offset):
    # Only for source supervision. The missing tail is not copied from the original.
    return torch.where(offset[:, None].bool(), delay(signal, -24), signal)


def rescue_loss(pred, raw, reference, label, keep, screened):
    wrong = keep & (raw.argmax(1) != label)
    recoverable = wrong & (reference.argmax(1) == label)
    chosen = recoverable if screened else wrong
    # Once the clean decision has at least 80% probability no extra margin is imposed.
    unmet = F.relu(F.cross_entropy(pred, label, reduction="none") + math.log(.8))
    scale = wrong.sum().clamp_min(max(1, len(label)//8))
    value = (unmet * chosen).sum() / scale
    counts = torch.stack((keep.new_ones(keep.shape).sum(), keep.sum(), wrong.sum(),
                          recoverable.sum(), chosen.sum(), (chosen & (unmet.detach() > 0)).sum()))
    return value, counts


def recovery_loss(net, arm, ref, project, x, y, s, offset, side):
    full, denoised, timing, counter = net.training_parts(y)
    loss = physical_loss(full, denoised, timing, y, x, s, offset)
    protect = arm in ("K2", "K4")
    with torch.no_grad():
        ground = project(x)
        t, h0 = b.forward(ref, ground, side)
        conf, label = t.softmax(1).max(1)
        keep = conf >= .95
        if protect:
            logits, _ = b.forward(ref, project(torch.cat((y, *counter))), side)
            alternatives = logits.reshape(4, len(y), -1)
            raw = alternatives[0]
        else:
            raw, _ = b.forward(ref, project(y), side)
        signal, _ = b.forward(ref, project(align_reference(s, offset)), side)
    features = project(full)
    pred, h = b.forward(ref, features, side)
    loss = loss + .26 * guide(pred, h, t, h0) + .08 * (
        F.cross_entropy(pred, label, reduction="none") * keep).mean()
    loss = loss + .10 * F.smooth_l1_loss(features, ground)
    if protect:
        loss = loss + .12 * identity_regret(pred, alternatives, label, keep)
    rescue, counts = rescue_loss(pred, raw, signal, label, keep, arm in ("K3", "K4"))
    net.counts.add_(counts)
    return loss + .08 * rescue, keep
