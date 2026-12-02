"""Waveform supervision for new DURA priors on legal paired source IQ."""

import torch


def normalized_error(current, reference, power):
    return (current - reference).abs().square().mean(-1) / power


def waveform_trajectory_loss(stages, guide, clean, anchor):
    """Use paired source clean and observable teacher IQ, with clean-anchor retention."""
    power = clean.abs().square().mean(-1).clamp_min(1e-7)
    paired = normalized_error(stages[:, :2], clean, power)
    strength = paired.new_tensor([.35, .65])[:, None]
    dual = .60 * paired.mean(1) + .40 * paired.amax(1)
    waveform = (strength * dual).sum(0).mean()

    anchor_error = normalized_error(anchor[:2], clean, power)
    teacher_error = normalized_error(guide[:, :2], clean, power)
    reliability = ((anchor_error + .01) / (teacher_error + .01)).clamp(.25, 1.25).detach()
    distillation = normalized_error(stages[:, :2], guide[:, :2], power)
    trajectory = (reliability * distillation).sum() / reliability.sum()

    spectrum = torch.fft.fft(stages[-1, :2], norm='ortho')
    reference = torch.fft.fft(clean, norm='ortho')
    magnitude = spectrum.abs() * reference.abs()
    alignment = (spectrum * reference.conj()).real / magnitude.clamp_min(1e-8)
    phase = ((1. - alignment.clamp(-1., 1.)) * reference.abs().square()).mean(-1) / power
    identity = normalized_error(stages[:, 2], anchor[2], power).mean()
    return waveform + .40 * trajectory + .12 * phase.mean() + .75 * identity
