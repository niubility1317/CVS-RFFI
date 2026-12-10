"""Distil the corrective amplitude action around a frozen native PAWR-Net anchor."""

import copy

import torch
from torch import nn
from torch.nn import functional as F

from . import packet_same_domain_dual as dual
from . import pawr_compression as compact
from . import pawr_compression_models as models


PARENT = '20261210-phase1-pawr-structured-distill-lora-wisig-s2026121171-r02'
MODES = ('aux_refine', 'action_kd', 'shape_kd')
NAMES = ('native_baseline', 'pawr_net', 'previous_compact', *MODES)


def block(y):
    return dual.net.block(y, 32 if y.shape[-1] < 512 else 128)


def rms(y):
    return dual.energy(y).clamp_min(1e-8).sqrt()


def unit(field, y):
    level = dual.energy(field.flatten(-2)).clamp_min(1e-20).sqrt()
    valid = level > 1e-7 * rms(y)
    return field * torch.where(valid, rms(y) / level, 0.)[:, None, None], valid


def inputs(y, mid, base):
    y, mid = block(y), block(mid)
    scale = rms(y)[..., None].clamp_min(1e-4)
    scale2 = scale.square()
    coarse = (mid - base) * base.conj() / scale2
    raw = (y - base) * base.conj() / scale2
    own = (base[..., 1:] * base[..., :-1].conj()) / scale2
    dphase = F.pad(own.imag, (1, 0), value=0.)
    mag = lambda a: (a.abs() / scale).clamp_min(1e-4).log().clamp(-8, 4)
    return torch.stack((mag(y), mag(mid), mag(base), raw.real, raw.imag, coarse.real,
                        coarse.imag, dphase), 2).clamp(-8, 8)


class ResidualBlock(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.spatial = nn.Conv1d(width, width, 7, padding=3 * dilation, dilation=dilation, groups=width)
        self.channel = nn.Conv1d(width, width, 1)

    def forward(self, x):
        return x + .5 * self.channel(F.silu(self.spatial(x)))


class Polisher(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        width = 16
        self.encoder = nn.Sequential(nn.Conv1d(9, width, 7, padding=3), nn.SiLU(),
                                     *(ResidualBlock(width, d) for d in (1, 2, 4)))
        self.amp = nn.Conv1d(width, 1, 1)
        nn.init.normal_(self.amp.weight, std=.01)
        nn.init.zeros_(self.amp.bias)
        self.evidence = nn.Sequential(nn.Linear(2 * width + 5, 24), nn.SiLU(), nn.Linear(24, 5))

    def direction(self, features, prior, y, base):
        axis = (prior * base.conj()).real / (base.abs().square() + .02 * rms(y)[:, None, None].square())
        features = torch.cat((features, axis.clamp(-4, 4)[:, :, None]), 2)
        b, windows, _, n = features.shape
        latent = self.encoder(features.reshape(b * windows, -1, n))
        d = (self.amp(latent).reshape(b, windows, n).tanh()) * base
        d, _ = unit(d, y)
        if self.mode == 'aux_refine':
            d = prior + .25 * d
        return *unit(d, y), latent.reshape(b, windows, -1, n)

    def estimate(self, latent, direction, base, y):
        details = dual.ladder.tiled_evidence(direction[:, None], base, y)[:, 0].mean(-1)
        d = (direction * base.conj()).real
        scale = dual.energy(y).clamp_min(1e-8)
        slope = d.mean((-2, -1)) / scale
        v = torch.cat((latent.mean((1, 3)), latent.amax((1, 3)), details, slope[:, None]), 1)
        return .20 * self.evidence(v)


def dose(model, features, prior, y, base, cutoff):
    direction, valid, latent = model.direction(features, prior, y, base)
    scores = model.estimate(latent, direction, base, y)
    feasible = dual.ladder.safe_grid(direction[:, None], base)[:, 0] & valid[:, None]
    factor, level = dual.ladder.dose_selection(scores, feasible, cutoff)
    return (base + direction * factor[:, None, None]).flatten(-2), direction, level + 1


class References:
    def __init__(self, project, side):
        self.side = side
        self.native, self.amp, self.dose, self.cut = compact.teacher(project, side)
        model_dir = project / 'runs' / PARENT / side / 'models'
        if side == 'wisig':
            self.aux = models.narrow_gain(self.native.gain, side).requires_grad_(False)
            aux = compact.weights(model_dir/'gain.pt', side, 'steps', compact.GAIN_STEPS)
            old_mode = 'gain32'
        else:
            self.aux = models.DuraStudent().cuda().requires_grad_(False)
            aux = compact.weights(model_dir/'dura.pt', side, 'steps', compact.DURA_STEPS)
            old_mode = 'dura_student'
        self.aux.load_state_dict(aux['state'], strict=True)
        self.aux.eval()
        old = compact.weights(model_dir/f'{old_mode}.pt', side, 'mode', old_mode)
        self.old_amp, self.old_dose = copy.deepcopy(self.amp), copy.deepcopy(self.dose)
        self.old_amp.load_state_dict(old['amplitude'], strict=True)
        self.old_dose.load_state_dict(old['dose'], strict=True)
        self.old_cut = torch.tensor(old['threshold'], device='cuda:0')
        self.anchor = self.native.dura if side == 'wisig' else self.native.gain
        self.original_aux = self.native.gain if side == 'wisig' else self.native.dura

    def primary(self, y):
        if self.side == 'wisig':
            mid, base, err, _, _ = dual.dura_forward(self.anchor, y)
            return mid, base, err
        return dual.lora_gain(self.anchor, y)

    def alternate(self, y, coordinates, compressed):
        arm = self.aux if compressed else self.original_aux
        if self.side == 'wisig':
            return arm(y)[1], coordinates
        obs, rot, rms = coordinates
        windows = obs.reshape(-1, 256)
        if compressed:
            _, restored, error = arm(windows)
        else:
            _, restored, error, _, _ = dual.dura_forward(arm, windows)
        restored = dual.complex_from_frames(y, restored.reshape_as(obs) - obs, rot, rms)
        error = (error.reshape_as(obs) * rot * rms).flatten(-2)
        return restored, error

    def correction(self, y, mid, base, coord, compressed):
        alt, err = self.alternate(y, coord, compressed)
        feat, b, p = dual.net.geometry((y, mid, base, alt, err))
        pure = dual.net.physical_actions(dual.net.signed_actions(p), y, b, 'gain_project')
        amp, dose, cut = (self.old_amp, self.old_dose, self.old_cut) if compressed else (
            self.amp, self.dose, self.cut)
        direction, valid = dual.edit_direction(amp, feat, pure, y, False)
        feasible = dual.ladder.safe_grid(direction[:, None], b)[:, 0] & valid[:, None]
        evidence = dual.ladder.tiled_evidence(direction[:, None], b, y)[:, 0]
        factor, level = dual.ladder.dose_selection(dose(feat, evidence), feasible, cut)
        z = (b + direction * factor[:, None, None]).flatten(-2)
        return z, direction, level + 1

    def parameters_for(self, variant, model):
        if variant == 'pawr_net':
            return models.parameter_count(self.anchor, self.original_aux, self.amp, self.dose)
        if variant == 'previous_compact':
            return models.parameter_count(self.anchor, self.aux, self.old_amp, self.old_dose)
        if variant == 'aux_refine':
            # The compact reference's direction head is executed. Its dose head is
            # bypassed for deployment and has no effect on the student's direction.
            return models.parameter_count(self.anchor, self.aux, self.old_amp, model)
        return models.parameter_count(self.anchor, model)

    def prior_direction(self, y, mid, base, coord):
        alt, err = self.alternate(y, coord, True)
        feat, b, p = dual.net.geometry((y, mid, base, alt, err))
        pure = dual.net.physical_actions(dual.net.signed_actions(p), y, b, 'gain_project')
        return dual.edit_direction(self.old_amp, feat, pure, y, False)[0]


def shape_score(base, direction, x, y, clean):
    target = dual.net.aligned_reference(base, x)
    level = dual.energy(y).clamp_min(1e-8)
    raw = dual.ladder.dose_value(base, direction[:, None], target, level, True)[:, 0]
    # Mix scale-sensitive and local-shape rewards. On clean packages zero remains
    # the optimum, with the same artificial clean penalty as the original ladder.
    return dual.ladder.marginal(raw, clean), dual.ladder.safe_grid(direction[:, None], base)[:, 0]


def action_loss(mode, direction, teacher, base, y, x, clean):
    target = dual.net.aligned_reference(base, x)
    error = direction - teacher
    mimic = (dual.energy(error.flatten(-2)) / dual.energy(y).clamp_min(1e-8)).mean()
    if mode == 'action_kd':
        return mimic
    gain = ((target - base) * base.conj()).real / (base.abs().square() + .03 * rms(y)[:, None, None].square())
    oracle, support = unit(gain.clamp(-.3, .3) * base, y)
    fit = dual.energy((direction - oracle).flatten(-2)) / dual.energy(y).clamp_min(1e-8)
    mask = support & ~clean
    fit = (fit * mask).sum() / mask.sum().clamp_min(1)
    edited = base + .003 * direction
    relative = rms(y)
    morphology = (dual.net.local_shape(edited, relative[:, None, None].square()) -
                  dual.net.local_shape(target, relative[:, None, None].square())).square()
    if mode == 'aux_refine':
        return .70 * mimic + .30 * fit + .10 * morphology.mean()
    return .35 * mimic + .65 * fit + .30 * morphology.mean()
