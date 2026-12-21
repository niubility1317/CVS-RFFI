"""Structured pruning and distillation at PDV4's active decision boundaries."""
import copy

import torch
from torch import nn
from torch.nn import functional as F

import anchor_state as anchor
import joint_response as joint
import packet_diversity as pdv
import twin_policy as twin
from lcf_prune import Temporal
from local_fusion import Recovery as Original
from panel import PDV_DISTILL_ARMS as ARMS
from risk_field import FOLDS, FoldLinear

# Seven selectable actions and the separate fallback. Noise features still couple
# all 43 actions through prior.adjust and therefore must be retained.
CHOICES = (0, *twin.TIME)
KEEP = (*CHOICES, joint.CONTROL)
COUNT = len(KEEP)
BASE = ARMS[:5]
# Index into the five base variants, paired with the local field readout.
READOUT = ((0, "full"), (1, "half"), (2, "refit"), (3, "refit"),
           (4, "refit"), (0, "refit"), (3, "half"), (3, "full"))


def config(key):
    if key not in ARMS:
        raise ValueError("Unknown deployment row")
    if key in BASE:
        return BASE.index(key), None
    return READOUT[ARMS.index(key)-len(BASE)]


def folded_slice(layer, inputs=None, outputs=None):
    """Physically gather different hidden channels per receiver fold."""
    w, b = layer.weight.detach(), layer.bias.detach()
    f = torch.arange(FOLDS)[:, None]
    if inputs is not None:
        w = w[f, inputs]
    if outputs is not None:
        w = w.transpose(1, 2)[f, outputs].transpose(1, 2)
        b = b.transpose(1, 2)[f, outputs].transpose(1, 2)
    short = FoldLinear(w.shape[1], w.shape[2])
    with torch.no_grad():
        short.weight.copy_(w)
        short.bias.copy_(b)
    return short


def reduce_pair(first, last, width):
    # Score the same neuron at both ends. Some next layers also take direct inputs.
    n = first.weight.size(2)
    strength = first.weight.detach().norm(dim=1) * last.weight.detach()[:, :n].norm(dim=2)
    keep = strength.topk(width, dim=1).indices.sort(dim=1).values
    tail = torch.arange(n, last.weight.size(1))[None].expand(FOLDS, -1)
    return (folded_slice(first, outputs=keep),
            folded_slice(last, inputs=torch.cat((keep, tail), 1)))


def trimmed_output(layer, stride):
    ix = torch.tensor([i*stride+j for i in KEEP for j in range(stride)])
    return folded_slice(layer, outputs=ix[None].expand(FOLDS, -1))


def index_ref(ref):
    return (ref != 0).long() * (COUNT-1)


def teacher_scores(net, x, ref):
    # Same fold-wise scores as the unmodified PDV4, before its mean-minus-sd.
    base, _, fixed, _ = anchor.scores(net(x, ref), ref).unbind(-1)
    raw = .5 * (base + fixed)
    raw = raw.scatter(2, ref[None, :, None].expand(FOLDS, -1, 1), 0.)
    return raw[:, :, list(KEEP)]


def choose(score, ref):
    value = score.mean(0) - score.std(0, unbiased=False)
    best, ix = value[:, :-1].max(1)
    ids = ref.new_tensor(CHOICES)
    return torch.where(best > 0, ids[ix], ref)


class Decision(nn.Module):
    def __init__(self, full, prune):
        super().__init__()
        self.prior = copy.deepcopy(full.prior)
        self.prior.output = trimmed_output(full.prior.output, 12)
        for name in ("shared", "difference"):
            getattr(self.prior, name)[2] = trimmed_output(getattr(full.prior, name)[2], 2)
        for name in ("stream", "anchor", "rates", "response"):
            setattr(self, name, copy.deepcopy(getattr(full, name)))
        self.rates[2] = trimmed_output(full.rates[2], 2)
        self.register_buffer("constant", full.constant.detach().clone())
        if prune:
            state = self.prior.state
            state[0], state[2] = reduce_pair(state[0], state[2], 48)
            self.stream[0], self.anchor[0] = reduce_pair(self.stream[0], self.anchor[0], 32)

    def forward(self, x, ref):
        b = len(x)
        rows = torch.arange(b, device=x.device)
        idx = index_ref(ref)
        features = x[None].expand(FOLDS, -1, -1)
        p = self.prior
        h = p.state(features)
        d = p.noise(h)
        adjusted = h + p.adjust(d.tanh())
        q = p.output(adjusted).view(FOLDS, b, COUNT, 12)
        taps = torch.cat((q, d.view(FOLDS, b, twin.N, 2)[:, :, list(KEEP)],
                          p.shared(h).view(FOLDS, b, COUNT, 2),
                          p.difference(adjusted).view(FOLDS, b, COUNT, 2)), 3)
        selected = taps[:, rows, idx]
        state = self.anchor(torch.cat((self.stream(features), selected), 2))
        logit = self.rates(state).view(FOLDS, b, COUNT, 2)
        logit = logit + self.response((taps-selected[:, :, None]).flatten(1, 2)).view_as(logit)
        fixed = anchor.advantage(self.constant[:, None, None], logit)
        expected = joint.local.nd.expected
        direct = torch.stack((expected(q)[0], expected(q[..., 2:])[0]), -1)
        a, b = twin.control.offset(direct, idx)
        score = .5 * (.5*(a+b) + fixed)
        return score.scatter(2, idx[None, :, None].expand(FOLDS, -1, 1), 0.)


class CompactBase(nn.Module):
    def __init__(self, original, variant):
        super().__init__()
        self.parent = copy.deepcopy(original.parent)
        self.parent.library.base.head[0] = nn.Identity()
        self.natural = copy.deepcopy(original.natural)
        self.hard = copy.deepcopy(original.hard)
        for curve in (self.natural, self.hard):
            curve.state = nn.Identity()  # no use for predicted global status at inference
            if variant in (1, 2, 3):
                c = curve.context
                c[0], c[2] = reduce_pair(c[0], c[2], 32)
        self.head = Decision(original.head, variant != 0)

    @torch.no_grad()
    def common(self, y):
        return self.from_parent(y,self.parent(y))

    @torch.no_grad()
    def from_parent(self,y,z):
        nd = joint.local.nd
        waves, coherence = nd.transplant(y, z)
        atoms = waves[:, joint.local.BASIS:] - z[:, None]
        features = nd.local_features(y, z, waves, coherence)
        iq = nd.waveform(self.parent.library.dsp, y, z)
        return z, atoms, features, iq

    def design(self, inputs):
        z, atoms, features, iq = inputs
        def measure(network):
            return torch.stack(joint.local.nd.expected(network(features, iq)[0]), -1)
        context, weights, ref = joint.design(iq, atoms, measure(self.natural), measure(self.hard))
        return z, atoms, context, weights, ref

    def apply_head(self, parts):
        z, atoms, x, weights, ref = parts
        pick = choose(self.head(x, ref), ref)
        coeff = weights[torch.arange(len(z), device=z.device), pick]
        return z + (coeff[:, :, None] * atoms).sum(1), pick, ref

    def forward(self, y):
        return self.apply_head(self.design(self.common(y)))[0]


class Recovery(nn.Module):
    def __init__(self, key, n, source=None):
        super().__init__()
        variant, field = config(key)
        if n not in (256, 8192):
            raise ValueError("Unknown native geometry")
        self.n = n
        if source is None:
            source = Original("LCF1", n)
        self.base = CompactBase(source.parent, variant)
        self.field = None if field is None else Temporal(source.editor.field, field != "full")
        self.eval().requires_grad_(False)

    def forward(self, y):
        if y.ndim != 2 or y.size(1) != self.n or y.dtype != torch.complex64:
            raise ValueError("Expected same-side native complex64 packets")
        a = self.base(y)
        return a if self.field is None else self.field(y, a)


def fold_loss(per_record, rx):
    mask = torch.arange(FOLDS, device=rx.device)[:, None] != rx[None]
    return ((per_record*mask).sum(1) / mask.sum(1).clamp_min(1)).sum()


def decision_loss(scores, teacher, effect, rx, guided):
    # Ensemble utility is not a training target: each student fold learns from
    # its matching teacher only. The last slot is the reference, never a proposal.
    scale = teacher.square().mean(2, keepdim=True).sqrt().clamp_min(.003)
    s, t = scores / scale, teacher / scale
    mse = F.smooth_l1_loss(s, t, reduction="none").mean(2)
    kl = F.kl_div(s.log_softmax(2), t.softmax(2), reduction="none").sum(2)
    total = mse + .5*kl
    if guided:
        # Only the seven proposed actions whose hit status differs from fallback.
        diff = effect[:, :-1]
        signed = s[:, :, :-1] * diff[None]
        term = (F.softplus(-signed)*diff.abs()[None]).sum(2) / diff.abs().sum(1).clamp_min(1)[None]
        total = total + .15*term
    return fold_loss(total, rx)
