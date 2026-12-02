"""Source-only loss on the actual native recognition input and fixed IQ statistics."""

from functools import partial

import numpy as np
import torch
from torch.nn import functional as F

from experiments.pamf_action_restore.operators import Action
from experiments.pamf_lora_main.dura_real_gain_coordinate_prior import clean_training_loss, source_phase, unit, wave_risk
from experiments.pamf_lora_main.dura_real_gain_coupled_solve import Observation, power
from experiments.pamf_lora_main.dura_real_gain_spectral_likelihood import source_precision


SPECTRAL_BANDS = 16
MOMENT_LAGS = (1, 2, 4)
TIME_GROUPS = 4
NATIVE_STAGE_WEIGHTS = (.10, .12, .12)
READOUT_WEIGHT = 1.
SIGNATURE_WEIGHT = .35
SOURCE_REGRET_WEIGHT = .60
GEOMETRY_WEIGHT = .15
CLEAN_READOUT_WEIGHT = .35
PSD_WEIGHT = .10


def normalize(wave, center):
    size = power(wave[..., :center]).mean((1, 2), keepdim=True).clamp_min(1e-12).sqrt()
    return wave / size


def matched_reference(reference, anchor, center, *, align_phase):
    if not align_phase:
        return reference
    phase = (reference[..., :center].conj() * anchor[..., :center]).sum(-1, keepdim=True)
    return reference * unit(phase)


def iq_risk(view, reference, center):
    center_risk = power(view[..., :center] - reference[..., :center]).mean((1, 2))
    if center == view.shape[-1]:
        return center_risk
    edge_risk = power(view[..., center:] - reference[..., center:]).mean((1, 2))
    return center_risk + .25 * edge_risk


def signature(view, center):
    """Per-window spectrum and short-lag linear and amplitude-dependent moments."""
    signal = view[..., :center]
    spectrum = torch.fft.fft(signal, norm='ortho')
    energy = power(spectrum).unflatten(-1, (SPECTRAL_BANDS, -1)).mean(-1)
    spectral = (.02 + energy).log()
    groups = signal.unflatten(-1, (TIME_GROUPS, -1))
    moment = []
    for lag in MOMENT_LAGS:
        head, tail = groups[..., lag:], groups[..., :-lag]
        products = head * tail.conj()
        scale = (power(head).mean(-1) * power(tail).mean(-1) + 1e-4).sqrt()
        linear = products.mean(-1) / scale
        amplitude = power(head)
        centered = amplitude - amplitude.mean(-1, keepdim=True)
        shape = (products * centered).mean(-1) / (scale * (1. + amplitude.mean(-1)))
        moment.extend((linear.real, linear.imag, shape.real.tanh(), shape.imag.tanh()))
    fields = [spectral.flatten(1), torch.stack(moment, dim=-1).flatten(1)]
    if center != view.shape[-1]:
        edges = view[..., center:].unflatten(-1, (2, -1))
        products = (edges[..., 1:] * edges[..., :-1].conj()).mean(-1)
        size = power(edges).mean(-1)
        relative = products / (size + .01)
        edge = torch.stack(((size + .02).log(), relative.real, relative.imag), dim=-1)
        fields.append(edge.flatten(1))
    return torch.cat(fields, dim=1)


def matched_geometry(left, right, reference):
    """Preserve source-clean inter-packet similarities without assigning labels."""
    center = reference.mean(0, keepdim=True)
    clean = F.normalize(reference - center, dim=1, eps=1e-6)
    a = F.normalize(left - center, dim=1, eps=1e-6)
    b = F.normalize(right - center, dim=1, eps=1e-6)
    return F.mse_loss(a @ b.T, clean @ clean.T)


def recognition_input(wave, *, aperture, center):
    return normalize(wave[:, None] if aperture is None else aperture(wave), center)


def training_loss(model, obs, clean, *, aperture, center):
    count = len(clean)
    lora = aperture is not None
    practical = Observation(*(value[:2 * count] for value in obs))
    action = Action(practical.kernel, practical.main, practical.image)
    stages, log_precision = model.real_prior(practical, action, use_gain=True)
    native_reference = clean.repeat(2, 1) / practical.scale
    if lora:
        rotation = source_phase(native_reference, practical.anchor, model.real_prior.groups)
        native_reference = (native_reference.unflatten(-1, (model.real_prior.groups, -1)) * rotation).flatten(1)
    native_risk = sum(weight * wave_risk(output, native_reference)
                      for weight, output in zip(NATIVE_STAGE_WEIGHTS, stages, strict=True))
    psd_loss = F.smooth_l1_loss(log_precision, source_precision(practical.received, action(native_reference)))

    with torch.no_grad():
        clean_view = recognition_input(clean, aperture=aperture, center=center)
        clean_signature = signature(clean_view, center)
        reference = clean_view.repeat(2, 1, 1)
        reference_signature = clean_signature.repeat(2, 1)
        original = recognition_input(practical.scale * practical.anchor, aperture=aperture, center=center)
        target = matched_reference(reference, original, center, align_phase=lora)
        original_risk = iq_risk(original, target, center)
        original_risk += SIGNATURE_WEIGHT * F.smooth_l1_loss(
            signature(original, center), reference_signature, reduction='none').mean(1)

    candidate = recognition_input(practical.scale * stages[-1], aperture=aperture, center=center)
    candidate_signature = signature(candidate, center)
    readout_risk = iq_risk(candidate, target, center)
    readout_risk += SIGNATURE_WEIGHT * F.smooth_l1_loss(
        candidate_signature, reference_signature, reduction='none').mean(1)
    regret = F.relu(readout_risk - original_risk)
    paired = (native_risk + READOUT_WEIGHT * readout_risk + SOURCE_REGRET_WEIGHT * regret).unflatten(0, (2, count))
    left, right = candidate_signature.unflatten(0, (2, count))
    practical_loss = .5 * (paired.mean() + paired.amax(0).mean())
    practical_loss = practical_loss + GEOMETRY_WEIGHT * matched_geometry(left, right, clean_signature) + PSD_WEIGHT * psd_loss

    clean_obs = Observation(*(value[2 * count:] for value in obs))
    clean_action = Action(clean_obs.kernel, clean_obs.main, clean_obs.image)
    low_readout = model.clean_solution(clean_obs, clean_action)
    low_view = recognition_input(low_readout, aperture=aperture, center=center)
    preservation = iq_risk(low_view, clean_view, center).mean()
    return clean_training_loss(model, obs, clean) + CLEAN_READOUT_WEIGHT * preservation, practical_loss


def native_aperture(runtime, waves, *, smoke):
    if runtime['dataset'] == 'wisig':
        return None, 256

    # The upstream must be bound before importing historical LoRa preprocessing.
    from experiments.pamf_lora_main.dura_real_gain_paired_lora import aperture_frontend
    from experiments.pamf_lora_main import w24_joint_pamf

    tracker, _ = aperture_frontend(runtime)
    if smoke:
        raw = torch.cat((waves[0][:1], waves[2][:1])).to(tracker.taps.device)
        actual = recognition_input(raw, aperture=tracker.aperture, center=384)
        interleaved = raw.detach().cpu().contiguous().view(torch.float32)
        packets = np.asarray(interleaved.tolist(), dtype=np.float32).view(np.complex64)
        official = w24_joint_pamf.received_aperture(packets, raw.device)
        if official.shape != (len(raw), 8, 2, 432) or actual.shape != (len(raw), 8, 432):
            raise ValueError('Expected eight registered W24 apertures per packet')
        expected = torch.complex(official[:, :, 0], official[:, :, 1])
        torch.testing.assert_close(actual, expected, rtol=3e-4, atol=3e-5)
        print('W24_SOURCE_APERTURE_EQUIVALENCE_PASS', len(raw), flush=True)
    return tracker.aperture, 384


def objective_factory(runtime, waves, *, smoke):
    aperture, center = native_aperture(runtime, waves, smoke=smoke)
    return partial(training_loss, aperture=aperture, center=center)
