"""Structured real-gain pruning and IQ-only DURA distillation for PAWR-Net."""

import copy

import torch
from torch import nn
from torch.nn import functional as F

from . import packet_same_domain_dual as dual
from .w24_packet_unet import AttentionBlock, PacketUNet, block


MODES = ('gain32', 'dura_student', 'both')
GAIN_WIDTH = 32


def grouped_keep(score, width):
    # Preserve equal populations in the eight original GroupNorm groups.
    groups = score.reshape(8, -1)
    local = groups.topk(width // 8, dim=1).indices.sort(1).values
    offsets = torch.arange(8, device=score.device)[:, None] * groups.size(1)
    return (offsets + local).flatten()


class NarrowAttention(AttentionBlock):
    def __init__(self, width):
        nn.Module.__init__(self)
        self.pre_attention = nn.LayerNorm(width)
        self.attention = nn.MultiheadAttention(width, 4, batch_first=True)
        self.pre_feed_forward = nn.LayerNorm(width)
        self.feed_forward = nn.Sequential(nn.Linear(width, 2 * width), nn.GELU(),
                                          nn.Linear(2 * width, width))


class NarrowPacketUNet(PacketUNet):
    """Remove dense channels while preserving the native time and spectral paths."""

    def __init__(self, teacher):
        width = GAIN_WIDTH
        super().__init__(across_chirps=True, center=teacher.center,
                         native_width=teacher.native_width)
        self.stem = block(12, width, 7)
        self.down = nn.ModuleList(block(width, width, stride=2) for _ in range(3))
        self.up = nn.ModuleList(block(2 * width, width) for _ in range(3))
        self.temporal = NarrowAttention(width)
        self.axis = NarrowAttention(width)
        self.time_edit = nn.Conv1d(width, 2, 5, padding=2)
        self.context = nn.Linear(width, 32)
        self.temporal_position = nn.Parameter(torch.empty(teacher.center // 8, width))
        self.chirp_position = nn.Parameter(torch.empty(8, width))
        self.to(teacher.stem[0].weight.device)
        self.initialize_from(teacher)

    @torch.no_grad()
    def initialize_from(self, teacher):
        src = teacher.state_dict()
        old_width = teacher.stem[0].out_channels
        # Rank in a shared residual basis using producer and consumer energy.
        score = teacher.stem[0].weight.square().mean((1, 2))
        score = score / score.mean().clamp_min(1e-12)
        for layer in (*teacher.down, *teacher.up):
            energy = layer[0].weight.square().mean((1, 2))
            score = score + energy / energy.mean().clamp_min(1e-12)
        keep = grouped_keep(score, GAIN_WIDTH)
        skips = torch.cat((keep, keep + old_width))
        qkv = torch.cat((keep, keep + old_width, keep + 2 * old_width))
        sliced = {}
        for k, dst in self.state_dict().items():
            value = src[k]
            if k in ('temporal_position', 'chirp_position'):
                value = value.index_select(1, keep)
            elif k.startswith(('stem.', 'down.', 'up.')) and k.endswith('weight') and value.ndim == 3:
                value = value.index_select(0, keep)
                if k.startswith(('down.', 'up.')):
                    value = value.index_select(1, skips if k.startswith('up.') else keep)
            elif k.startswith(('stem.', 'down.', 'up.')):
                value = value.index_select(0, keep)
            elif k in ('time_edit.weight', 'context.weight'):
                value = value.index_select(1, keep)
            elif k.startswith(('temporal.', 'axis.')):
                arm, sub = k.split('.', 1)
                if sub.startswith('feed_forward.'):
                    first = src[arm + '.feed_forward.0.weight']
                    last = src[arm + '.feed_forward.2.weight']
                    rank = first.square().mean(1) * last.square().mean(0)
                    hidden = rank.topk(2 * GAIN_WIDTH).indices.sort().values
                    if sub == 'feed_forward.0.weight':
                        value = value.index_select(0, hidden).index_select(1, keep)
                    elif sub == 'feed_forward.0.bias':
                        value = value.index_select(0, hidden)
                    elif sub == 'feed_forward.2.weight':
                        value = value.index_select(0, keep).index_select(1, hidden)
                    else:
                        value = value.index_select(0, keep)
                elif sub == 'attention.in_proj_weight':
                    value = value.index_select(0, qkv).index_select(1, keep)
                elif sub == 'attention.in_proj_bias':
                    value = value.index_select(0, qkv)
                elif sub == 'attention.out_proj.weight':
                    value = value.index_select(0, keep).index_select(1, keep)
                else:
                    value = value.index_select(0, keep)
            if value.shape != dst.shape:
                raise ValueError(f'Dense pruning shape mismatch at {k}: {value.shape}, {dst.shape}')
            sliced[k] = value
        self.load_state_dict(sliced, strict=True)


def narrow_gain(teacher, side):
    gain = copy.deepcopy(teacher)
    gain.core = NarrowPacketUNet(teacher.core)
    if side == 'lora':
        gain.core.innovation = copy.deepcopy(teacher.core.innovation)
    return gain


class DuraStudent(nn.Module):
    """Learn DURA's coarse, restored and measurement-residual observations."""

    cg_per_window = 0

    def __init__(self):
        super().__init__()
        width = 32
        self.stem = nn.Conv1d(2, width, 7, padding=3)
        self.blocks = nn.ModuleList(
            nn.Sequential(nn.Conv1d(width, width, 5, dilation=d, padding=2 * d),
                          nn.GroupNorm(8, width), nn.SiLU())
            for d in (1, 2, 4, 8)
        )
        self.readout = nn.Conv1d(width, 6, 5, padding=2)
        nn.init.normal_(self.readout.weight, std=.002)
        nn.init.zeros_(self.readout.bias)

    def forward(self, y):
        scale = dual.energy(y).clamp_min(1e-8).sqrt()[:, None]
        feat = F.silu(self.stem(dual.net.pair(y / scale)))
        for layer in self.blocks:
            feat = feat + .5 * layer(feat)
        output = self.readout(feat)
        first, last, residual = (dual.net.complex_iq(z) * scale for z in output.split(2, dim=1))
        return y + first, y + last, residual


def waves(side, gain, dura, y):
    if side == 'wisig':
        coarse, gain_end = gain(y)
        native = y
    else:
        coarse, gain_end, (native, rot, rms) = dual.lora_gain(gain, y)
    tiles = native.reshape(-1, 256)
    if isinstance(dura, DuraStudent):
        d_mid, d_end, error = dura(tiles)
    else:
        d_mid, d_end, error, _, _ = dual.dura_forward(dura, tiles)
    if side == 'lora':
        d_mid = dual.complex_from_frames(y, d_mid.reshape_as(native) - native, rot, rms)
        d_end = dual.complex_from_frames(y, d_end.reshape_as(native) - native, rot, rms)
        error = (error.reshape_as(native) * rot * rms).flatten(-2)
    return coarse, gain_end, d_mid, d_end, error


class Branches(nn.Module):
    def __init__(self, side, gain, dura):
        super().__init__()
        self.side = side
        self.gain = gain
        self.dura = dura

    def parts(self, y):
        gain_mid, gain, dura_mid, dura, error = waves(self.side, self.gain, self.dura, y)
        if self.side == 'wisig':
            return dura_mid, dura, gain, error
        return gain_mid, gain, dura, error


def fit_error(actual, expected, origin, received):
    floor = .02 * dual.energy(received).clamp_min(1e-8)
    return (dual.energy(actual - expected) / (dual.energy(expected - origin) + floor)).mean()


def branch_loss(kind, actual, expected, y, x, clean):
    if kind == 'gain':
        mid, end = actual
        t_mid, t_end = expected
        imitate = (.25 * fit_error(mid, t_mid, y, y) + .50 * fit_error(end, t_end, y, y)
                   + .25 * fit_error(end - mid, t_end - t_mid, torch.zeros_like(y), y))
    else:
        mid, end, error = actual
        t_mid, t_end, t_error = expected
        imitate = (.25 * fit_error(mid, t_mid, y, y) + .55 * fit_error(end, t_end, y, y)
                   + .20 * fit_error(error, t_error, torch.zeros_like(y), y))
    # Anchor clean packets without aligning or normalizing away the amplitude.
    keep = dual.energy(end - x) / dual.energy(y).clamp_min(1e-8)
    return imitate + .05 * (keep * clean).sum() / clean.sum().clamp_min(1)


def parameter_count(*modules):
    seen = {id(p): p for module in modules for p in module.parameters()}
    return sum(p.numel() for p in seen.values())
