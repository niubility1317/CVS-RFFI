"""Learn source-only waveform corrections that improve clean error and teacher margin."""

from contextlib import contextmanager
from functools import partial

import torch
from torch import nn

from experiments.pamf_lora_main import shared_spectral_retention as base


RUN = '20261130-phase1-shared-projected-margin-train-s2026113031-r01'
SCREEN = '20261130-phase1-shared-projected-margin-pilot-s2026113031-r01'
MODULE = 'experiments.pamf_lora_main.shared_projected_margin'
retention_proof = base.fixed_proof
retention_objective = base.objective


class ProjectedMarginRetention(nn.Module):
    """A real-gain update on the anchor, quadrature, and physical proposal spectra."""

    def __init__(self):
        super().__init__()
        self.gain = nn.Sequential(nn.Conv1d(6, 24, 5, padding=2), nn.SiLU(),
                                  nn.Conv1d(24, 24, 3, padding=1), nn.SiLU(),
                                  nn.Conv1d(24, 3, 3, padding=1))
        nn.init.zeros_(self.gain[-1].weight)
        nn.init.zeros_(self.gain[-1].bias)

    def forward(self, received, anchor, proposal):
        width = base.WIDTH[anchor.shape[-1]]
        overlap = (anchor.conj() * proposal).sum(-1, keepdim=True)
        magnitude = overlap.abs()
        align = torch.where(magnitude > 1e-8, overlap.conj() / magnitude.clamp_min(1e-8),
                            torch.ones_like(overlap))
        y, a, p = (torch.fft.fft(wave.unflatten(-1, (-1, width)), norm='ortho')
                   for wave in (received, anchor, proposal * align))
        scale = base.packet_scale(anchor).unsqueeze(-1)
        axis = a / a.abs().clamp_min(1e-8)
        difference = p - a
        polar = difference * axis.conj()
        features = torch.stack((torch.log1p(y.abs()/scale), torch.log1p(a.abs()/scale),
                                torch.log1p(p.abs()/scale), polar.real/scale, polar.imag/scale,
                                (y*axis.conj()).real/scale), dim=-2).clamp(-8, 8)
        gain = base.GAIN_LIMIT * self.gain(features.flatten(0, 1)).tanh()
        radial, quadrature, physical = gain.reshape(*a.shape[:-1], 3, width).unbind(-2)
        correction = torch.complex(radial, quadrature)*a + physical*difference
        correction = torch.fft.ifft(correction, norm='ortho').flatten(-2)
        scale = (base.RADIUS * base.packet_scale(anchor) / base.packet_scale(correction)).clamp_max(1)
        return anchor + correction*scale


def projected_step(anchor, reference, gradient):
    """Cap the joint direction so a source clean error cannot increase."""
    error = reference - anchor
    error_norm = error.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    gradient_norm = gradient.norm(dim=-1, keepdim=True)
    direction = gradient / gradient_norm.clamp_min(1e-8) + error / error_norm
    direction = direction / direction.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    feasible = 1.8 * (direction.conj() * error).sum(-1, keepdim=True).real.clamp_min(0)
    radius = base.RADIUS * anchor.norm(dim=-1, keepdim=True)
    step = torch.minimum(radius, feasible) * (gradient_norm > 1e-8)
    return anchor + step*direction


def waveform_teacher(teacher, reference, anchor, student, labels, repairable, anchor_margin):
    probe = anchor.detach().requires_grad_(True)
    score = (base.margin(teacher(probe), labels) * repairable).sum()
    gradient, = torch.autograd.grad(score, probe)
    with torch.no_grad():
        target = projected_step(anchor, reference, gradient)
        better_margin = base.margin(teacher(target), labels) > anchor_margin
        clean_error = (target-reference).abs().square().sum(-1)
        original_error = (anchor-reference).abs().square().sum(-1)
        accepted = repairable & better_margin & (clean_error < original_error)
    radius = base.RADIUS * base.packet_scale(anchor)
    error = ((student-target) / radius).abs().square().mean(-1)
    return (error * accepted).sum() / accepted.sum().clamp_min(1), accepted.sum()


def fixed_proof(dataset):
    return dict(retention_proof(dataset), waveform_teacher='bounded joint clean-error and pseudo-class margin step',
                teacher_scope='source-only, pseudo-label anchor misses, actual margin and clean error improve',
                waveform_coefficient=1., matching_radius=base.RADIUS)


@contextmanager
def projected_scope():
    settings = dict(RUN=RUN, SCREEN=SCREEN, MODULE=MODULE, SpectralRetention=ProjectedMarginRetention,
                    fixed_proof=fixed_proof, objective=partial(retention_objective, waveform_teacher=waveform_teacher))
    previous = {name: getattr(base, name) for name in settings}
    try:
        for name, value in settings.items():
            setattr(base, name, value)
        yield
    finally:
        for name, value in previous.items():
            setattr(base, name, value)


if __name__ == '__main__':
    with projected_scope():
        base.main()
