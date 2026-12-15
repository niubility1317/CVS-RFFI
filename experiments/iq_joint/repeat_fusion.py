"""Within-packet repeated measurements. The only external inference input is IQ."""
import torch
from torch import nn
from torch.nn import functional as F

from iq_inverse import power, delay, Residual, iq
from measurement import NativeMeasurement, physical_loss
from fit import guide
import bindings as b

RUN = "20261215-phase1-iq-repeat-wisig-lora-m8-r07"
ARMS = ("P1", "P2", "P3", "P4")
SEED = 2026121541
STEPS = 4000
# The first strong nontrivial autocorrelation peaks of each source training bank.
PERIOD = {256: 20, 8192: 1024}


def repeated_reference(y, period):
    """Predict each block from other complete blocks with complex least squares."""
    batch, n = y.shape
    blocks = F.pad(y, (0, (-n) % period)).reshape(batch, -1, period)
    gram = blocks @ blocks.conj().transpose(1, 2)
    energy = gram.diagonal(dim1=1, dim2=2).real.clamp_min(1e-7)
    alpha = gram / energy[:, None, :]
    corr = (power(gram) / (energy[:, :, None] * energy[:, None, :])).clamp_max(1.)
    valid = ~torch.eye(blocks.size(1), device=y.device, dtype=torch.bool)
    if n % period:
        # The incomplete tail can receive a prediction, but never serves as a donor.
        valid[:, -1] = False
    weight = corr.square() * valid
    line = (weight * alpha) @ blocks
    reference = (line + .05 * blocks) / (.05 + weight.sum(-1, keepdim=True))
    confidence = weight.amax(-1, keepdim=True).expand_as(blocks.real)
    return reference.reshape(batch, -1)[:, :n], confidence.reshape(batch, -1)[:, :n]


class RepeatCorrection(nn.Module):
    """Learn a local complex innovation filter in the native observation frame."""
    def __init__(self, bounded=False):
        super().__init__()
        self.bounded = bounded
        self.kernel = nn.Sequential(nn.Conv1d(14, 48, 7, padding=3),
            *[Residual(48, d) for d in (1, 4, 16, 64)], nn.Conv1d(48, 6, 1))
        nn.init.zeros_(self.kernel[-1].weight)
        nn.init.zeros_(self.kernel[-1].bias)

    def forward(self, y, s):
        ref, confidence = repeated_reference(y, PERIOD[int(y.shape[1])])
        innovation = ref - s
        scalar = torch.stack((confidence, power(innovation).log1p(),
                              power(y - s).log1p(), power(ref).log1p()), dim=1)
        inputs = torch.cat((iq(y), iq(s), iq(ref), iq(y - s), iq(innovation), scalar), 1)
        v = self.kernel(inputs).tanh()
        left, center, right = torch.complex(v[:, ::2], v[:, 1::2]).unbind(1)
        if self.bounded:
            # Compare the size of the proposed change with the observed denoising residual.
            local = F.avg_pool1d(torch.stack((power(y - s), power(innovation)), 1),
                                 kernel_size=17, stride=1, padding=8, count_include_pad=False)
            ratio = ((local[:, 0] + 1e-6) / (local[:, 1] + 1e-6)).clamp_max(1.)
            innovation = innovation * ratio.sqrt() * confidence.sqrt().sqrt()
        return s + .9 * center * innovation + .25 * (
            left * delay(innovation, 1) + right * delay(innovation, -1))


class Repeated(nn.Module):
    def __init__(self, arm):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(arm)
        self.base = NativeMeasurement("S3")
        self.repeat = RepeatCorrection() if arm in ("P2", "P4") else None

    def forward(self, y, *, aux=False, omit=""):
        return self.base.recover(y, aux, omit, None if omit == "repeat" else self.repeat)

    def optimizer_groups(self):
        groups = [{"params": self.base.parameters()}]
        if self.repeat is not None:
            groups.append({"params": self.repeat.parameters(), "lr": .00032})
        return groups


def margin(logits, label):
    chosen = logits.gather(1, label[:, None]).squeeze(1)
    other = logits.masked_fill(F.one_hot(label, logits.shape[1]).bool(), -torch.inf)
    return chosen - other.amax(1)


def paired_margin(pred, raw, clean, keep):
    """Balance already-matching and mismatched confident source teacher decisions."""
    label = clean.argmax(1)
    before = margin(raw, label)
    bound = margin(clean, label).clamp(0., 3.)
    matched = raw.argmax(1).eq(label)
    goal = torch.where(matched, torch.minimum(bound, before.clamp_min(.5)), bound)
    cost = F.relu(goal - margin(pred, label))
    groups = torch.stack((keep & matched, keep & ~matched))
    return ((cost[None, :] * groups).sum(1) / groups.sum(1).clamp_min(1)).mean()


def repeat_loss(net, arm, ref, project, x, y, s, offset, side):
    z, denoised, logits = net(y, aux=True)
    value = physical_loss(z, denoised, logits, y, x, s, offset)
    protect = arm in ("P3", "P4")
    with torch.no_grad():
        ground = project(x)
        teacher, h0 = b.forward(ref, ground, side)
        conf, label = teacher.softmax(1).max(1)
        keep = conf >= .95
        if protect:
            raw, _ = b.forward(ref, project(y), side)
    inputs = project(z)
    pred, h = b.forward(ref, inputs, side)
    value = value + .26 * guide(pred, h, teacher, h0) + .08 * (
        F.cross_entropy(pred, label, reduction="none") * keep).mean()
    value = value + .10 * F.smooth_l1_loss(inputs, ground)
    if protect:
        value = value + .10 * paired_margin(pred, raw, teacher, keep)
    return value, keep
