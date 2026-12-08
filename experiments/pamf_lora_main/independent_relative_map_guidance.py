"""Frozen same-domain readouts for task-guided source-only restoration."""

from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.cric_dura_comparison.io import read
from experiments.pamf_lora_main.dura_real_gain_fit import DEVICE, LORA_GAIN
from experiments.pamf_lora_main.independent_relative_map import EDIT_LIMIT, rms
from experiments.pamf_lora_main.shared_practical_urban_run import exact_forward_surrogate, source_teacher


def training_reader(rt, side, *, return_features=False):
    if side == 'wisig':
        return source_teacher(rt, side, return_features=return_features)

    # Activate the registered LoRa archive through fit_pools before importing
    # this reader. Only its own classifier weights and stateless tracker are used.
    from experiments.pamf_lora_main import w24_joint_pamf as joint
    from experiments.pamf_lora_main.w24_packet_reconstruction import source_tools

    source = Path(rt['project'])/'runs'/LORA_GAIN/'frequency_inphase_native'
    original = read(source/'fit-inputs.json')
    joint.activate(original)
    contract = joint.source_contract(Path(original['source_root']))
    reader = joint.load_classifier(original, contract, DEVICE)
    tracker, _ = source_tools(original, DEVICE)
    tracker.requires_grad_(False)

    def classify(wave):
        incoming = wave.detach().contiguous().view(torch.float32).cpu()
        raw = np.from_dlpack(incoming).view(np.complex64)
        exact = joint.received_aperture(raw, DEVICE)
        if wave.requires_grad:
            surrogate, _ = joint.normalize_aperture(tracker.aperture(wave))
            exact = exact_forward_surrogate(exact, surrogate)
        result = reader(exact)
        return result if return_features else result[0]

    return classify


def distribution_error(logits, target):
    return F.kl_div(logits.log_softmax(-1), target, reduction='none').sum(-1)


def clean_feature_loss(features, clean_features):
    """Match each of two source views and the quiet replay to its own Clean embedding."""
    batch = len(clean_features)
    targets = torch.cat((clean_features.repeat(2, 1), clean_features[::4]))
    errors = 1. - F.cosine_similarity(features, targets, dim=-1, eps=1.e-6)
    paired = errors[:2 * batch].reshape(2, batch)
    return .65 * paired.mean() + .35 * paired.amax(0).mean() + errors[2 * batch:].mean()


def fingerprint_loss(reader, result, targets, batch):
    """Match the clean decision on both observed views and protect the clean readout."""
    n_view = batch * 2
    waves = torch.cat((result.restored, result.coarse[:n_view]))
    output, coarse = reader(waves).split((len(result.restored), n_view))
    paired_target = targets.repeat(2, 1)
    identity = distribution_error(output[:n_view], paired_target).reshape(2, batch)
    protect = distribution_error(output[n_view:], targets[::4])
    anchor_error = distribution_error(coarse, paired_target)
    return .65 * identity.mean() + .35 * identity.amax(0).mean() + .25 * anchor_error.mean() + protect.mean()


def native_clean_target(clean, observed):
    """Match the receive scale while keeping the recorded source phase and sample grid."""
    reference = clean.repeat(len(observed) // len(clean), 1)
    return reference * rms(observed) / rms(reference)


SOURCE_REFERENCES = ('receive_signal', 'timing_phase_aligned_clean', 'phase_aligned_clean', 'native_clean')
NATIVE_DELAY_REFERENCE = 'native_clean_reliable_delay'
NATIVE_DELAY_MIN_SAMPLES = 8
NATIVE_DELAY_MIN_COHERENCE = .80


def _source_alignment(clean, signal):
    """Align paired source IQ to the receive signal without wrapping packet edges."""
    length = clean.shape[-1]
    radius = min(48, length - 1)
    shifts = torch.arange(-radius, radius + 1, device=clean.device)
    product = torch.fft.fft(signal, 2 * length) * torch.fft.fft(clean, 2 * length).conj()
    match = torch.fft.ifft(product).index_select(-1, shifts.remainder(2 * length))
    energy = F.pad(clean.abs().square().cumsum(-1), (1, 0))
    energy = energy[:, length - shifts.clamp_min(0)] - energy[:, (-shifts).clamp_min(0)]
    normalized = match.abs() / energy.clamp_min(1.e-12).sqrt()
    best = normalized.argmax(-1, keepdim=True)
    lag = shifts[best]
    position = torch.arange(length, device=clean.device) - lag
    aligned = clean.gather(-1, position.clamp(0, length - 1)) * ((position >= 0) & (position < length))

    def with_phase(wave, dot):
        magnitude = dot.abs()
        phase = torch.where(magnitude > 1.e-8, dot / magnitude.clamp_min(1.e-8), 1.)
        return wave * phase

    alignment = with_phase(aligned, match.gather(-1, best))
    phase_only = with_phase(clean, (signal * clean.conj()).sum(-1, keepdim=True))
    coherence = normalized.gather(-1, best) / signal.norm(dim=-1, keepdim=True).clamp_min(1.e-8)
    return alignment, phase_only, lag.squeeze(-1), coherence.squeeze(-1)


def clean_in_receive_coordinates(clean, signal):
    aligned, phase_aligned, _, _ = _source_alignment(clean, signal)
    return aligned, phase_aligned


@torch.no_grad()
def closest_source_reference(reader, clean, observed, signal, targets, *, resolve_delay=False):
    """Select the smallest RMS edit that preserves the frozen clean decision and margin."""
    aligned, phase_aligned, lag, coherence = _source_alignment(clean, signal)
    native_required = ((lag.abs() >= NATIVE_DELAY_MIN_SAMPLES) & (coherence >= NATIVE_DELAY_MIN_COHERENCE)
                       if resolve_delay else torch.zeros_like(lag, dtype=torch.bool))
    candidates = torch.stack((signal, aligned, phase_aligned, clean))
    candidates = candidates * rms(observed) / rms(candidates)
    labels = targets.argmax(-1)
    floor = decision_gap(targets.clamp_min(1.e-12).log(), labels).clamp(0., .5)
    distance = (candidates - observed).abs().square().mean(-1)
    clean_distance = (clean - observed).abs().square().mean(-1)

    def supports(scores, labels, floor):
        labels = labels.expand(scores.shape[:-1])
        return (scores.argmax(-1) == labels) & (decision_gap(scores, labels) >= floor - 1.e-5)

    verified_signal = supports(reader(candidates[0]), labels, floor)
    alternative_distance = torch.minimum(distance[1:].amin(0), clean_distance)
    unresolved = native_required | ~verified_signal | (distance[0] > alternative_distance)
    result = candidates[0].clone()
    choice = torch.zeros_like(labels)
    if bool(unresolved.any()):
        alternatives = candidates[1:, unresolved]
        scores = reader(alternatives.flatten(0, 1)).unflatten(0, alternatives.shape[:2])
        eligible = supports(scores, labels[unresolved], floor[unresolved])
        # The original clean wave was already classified when producing targets.
        # Retain its exact scale if rescaling changes the required clean margin.
        alternatives[-1] = torch.where(eligible[-1, :, None], alternatives[-1], clean[unresolved])
        eligible[-1] = True
        compared = torch.cat((result[None, unresolved], alternatives))
        allowed = torch.cat((verified_signal[None, unresolved], eligible))
        # Resolvable receive delay must use the recorded sample grid. The clean
        # fallback above still protects the frozen reader at its original scale.
        force = native_required[unresolved]
        allowed[:-1] &= ~force
        error = (compared - observed[unresolved]).abs().square().mean(-1)
        indices = error.masked_fill(~allowed, torch.inf).argmin(0)
        result[unresolved] = compared[indices, torch.arange(len(indices), device=clean.device)]
        choice[unresolved] = torch.where(force, len(SOURCE_REFERENCES), indices)
    return result, choice


def anchor_objective(model, reader, clean, views, targets, rows, *, receive_signal=None,
                     canonical_parameters=None, source_reference=None, clean_features=None):
    reference = clean[rows]
    observed = views[:, rows].flatten(0, 1)
    quiet = reference[::4]
    raw = torch.cat((observed, quiet))
    prepared = model.prepare(raw)
    normalized, _, scale, coarse, spectral, action, variance = prepared
    coarse = torch.complex(coarse[:, 0], coarse[:, 1]) * scale
    noisy_iq, quiet_iq = coarse.split((len(observed), len(quiet)))
    scores = reader(coarse)
    feature_error = 0.
    if clean_features is not None:
        scores, features = scores
        feature_error = clean_feature_loss(features, clean_features[rows])
    noisy_scores, quiet_scores = scores.split((len(observed), len(quiet)))
    clean_targets = targets[rows]
    logits_error = distribution_error(noisy_scores, clean_targets.repeat(2, 1)).reshape(2, -1)
    preserve = distribution_error(quiet_scores, clean_targets[::4]).mean()
    fingerprint = .65 * logits_error.mean() + .35 * logits_error.amax(0).mean() + preserve + feature_error
    identity = (quiet_iq - quiet).abs().square().mean()
    if canonical_parameters is not None:
        target = (native_clean_target(reference, observed) if source_reference is None
                  else source_reference[:, rows].flatten(0, 1))
        waveform = ((noisy_iq - target) / scale[:len(observed)]).abs().square().mean()
        signal = receive_signal[:, rows].flatten(0, 1)
        measured = torch.cat((signal, quiet)) / scale
        modeled = action(torch.cat((target, quiet)) / scale)
        mapping_error = (measured - modeled).abs().square().mean()
        noise = (normalized - measured).abs().square().mean(-1, keepdim=True)
        noise_fit = F.smooth_l1_loss(variance.log(), noise.clamp_min(1.e-8).log())
        physical = waveform + 2. * identity + .10 * mapping_error + .01 * noise_fit
        return projected_waveform_objective(physical, fingerprint, canonical_parameters)

    paired_clean = reference.repeat(2, 1)
    cross = (noisy_iq * paired_clean.conj()).mean(-1, keepdim=True)
    rotation = (cross / cross.abs().clamp_min(1.e-8)).detach()
    wave = (noisy_iq - rotation * paired_clean).abs().square().mean()
    measured = normalized
    spectral_fit = 0.
    if receive_signal is not None:
        noiseless = receive_signal[:, rows].flatten(0, 1)
        measured = torch.cat((noiseless, quiet)) / scale
        # The simulator signal still carries the receive action. Only its
        # independent additive noise has been removed.
        expected = model.gains[0].spectrum(measured)
        spectrum = model.gains[0].spectrum(spectral)
        spectral_fit = ((spectrum - expected).abs().square() / (.10 + expected.abs())).mean()
    match = (measured - action(torch.cat((paired_clean, quiet)) / scale)).abs().square().mean(-1, keepdim=True)
    residual_power = (normalized - measured).abs().square().mean(-1, keepdim=True) if receive_signal is not None else match.detach()
    noise_fit = F.smooth_l1_loss(variance.log(), residual_power.clamp_min(1.e-8).log())
    return fingerprint + .10 * wave + 2. * identity + .10 * match.mean() + .01 * noise_fit + .25 * spectral_fit


def clean_class_margin(logits, labels):
    reference = logits.gather(-1, labels[..., None]).squeeze(-1)
    rivals = logits.scatter(-1, labels[..., None], -torch.inf)
    return reference - rivals.logsumexp(dim=-1)


def bounded_edit_target(anchor, difference):
    limit = EDIT_LIMIT * rms(anchor)
    return anchor + difference * (limit / rms(difference)).clamp_max(1.)


TEACHER_EDIT_STEPS = 8
TEACHER_EDIT_RADII = (0., .0001, .001, .005)


@torch.no_grad()
def teacher_repair_target(reader, anchor, input_scale, probabilities, fallback):
    """Use the small, verified same-packet Clean repair of a mismatched source anchor."""
    label = probabilities.argmax(-1)
    mismatched = reader(anchor).argmax(-1) != label
    if not bool(mismatched.any()):
        return fallback, mismatched

    scale = input_scale[mismatched]
    origin = anchor[mismatched] / scale
    current = origin
    target = probabilities[mismatched]
    radii = origin.real.new_tensor(TEACHER_EDIT_RADII)[:, None, None]
    repeated = target.repeat(len(radii), 1)
    index = torch.arange(len(current), device=current.device)
    for _ in range(TEACHER_EDIT_STEPS):
        with torch.enable_grad():
            current = current.detach().requires_grad_(True)
            error = distribution_error(reader(current * scale), target)
            gradient, = torch.autograd.grad(error.sum(), current)
        if not bool(gradient.isfinite().all()):
            raise FloatingPointError('Nonfinite source-only teacher repair direction')
        displacement = current.detach() - origin - radii * gradient / rms(gradient)
        bank = bounded_edit_target(origin, displacement)
        logits = reader((bank * scale).flatten(0, 1))
        error = distribution_error(logits, repeated).reshape(len(radii), len(current))
        best = error.argmin(0)
        current = bank[best, index]
    restored = current * scale
    accepted = reader(restored).argmax(-1) == label[mismatched]
    result = fallback.clone()
    chosen = mismatched.clone()
    chosen[mismatched] = accepted
    result[chosen] = restored[accepted]
    return result, chosen


def projected_clean_target(anchor, reference):
    """Fit the phase-aligned source waveform inside the actual edit budget."""
    cross = (anchor * reference.conj()).mean(-1, keepdim=True)
    magnitude = cross.abs()
    rotation = torch.where(magnitude > 1.e-8, cross / magnitude.clamp_min(1.e-8), 1.)
    return bounded_edit_target(anchor, rotation * reference - anchor)


def waveform_edit_loss(output, target, anchor, count, repaired=None, *, repair_only=False):
    scale = rms(anchor)
    if repaired is not None:
        edit_scale = torch.maximum(rms(target - anchor), .1 * scale)
        scale = torch.where(repaired[:, None], edit_scale, scale)
    late_error = ((output.restored[:count] - target) / scale).abs().square()
    early_error = ((output.first[:count] - target) / scale).abs().square()
    if repair_only:
        item_error = late_error.mean(-1) + .35 * early_error.mean(-1)
        return (item_error * repaired).sum() / repaired.sum().clamp_min(1.)
    return late_error.mean() + .35 * early_error.mean()


def denoising_terms(model, clean, views, receive_signal, rows, *, canonical=False, source_reference=None,
                    repairs=None):
    observed = views[:, rows].flatten(0, 1)
    quiet = clean[rows][::4]
    output = model.restore(torch.cat((observed, quiet)))
    count = len(observed)
    anchor = output.coarse[:count].detach()
    if source_reference is not None:
        correction = source_reference[:, rows].flatten(0, 1) - anchor
    elif canonical:
        correction = native_clean_target(clean[rows], observed) - anchor
    else:
        correction = receive_signal[:, rows].flatten(0, 1) - observed
    target = bounded_edit_target(anchor, correction)
    identity = (output.restored[-len(quiet):] - quiet).abs().square().mean()
    repaired = repairs[:, rows].flatten() if repairs is not None else None
    return output, waveform_edit_loss(output, target, anchor, count, repaired) + 2. * identity


def denoising_objective(model, clean, views, receive_signal, rows, *, canonical=False, source_reference=None,
                        reader=None, clean_features=None, parameters=None, repairs=None):
    """Teach the temporal priors to remove observed noise before fitting spectral gains."""
    output, waveform = denoising_terms(model, clean, views, receive_signal, rows, canonical=canonical,
                                      source_reference=source_reference, repairs=repairs)
    if clean_features is None:
        return waveform
    _, features = reader(output.restored)
    return projected_waveform_objective(waveform, clean_feature_loss(features, clean_features[rows]), parameters)


def decision_gap(logits, labels):
    selected = logits.gather(-1, labels[..., None]).squeeze(-1)
    competitor = logits.scatter(-1, labels[..., None], -torch.inf).amax(-1)
    return selected - competitor


def feasible_margin(labels, *reference_scores):
    """Use a positive margin only when at least one frozen reference supports the clean decision."""
    return torch.stack([decision_gap(logits, labels) for logits in reference_scores]).amax(0).clamp(0., .5)


def merge_refinement_gradients(waveform, fingerprint):
    # Remove the opposing component and limit the task gradient relative to the physical gradient.
    wave_power = torch.stack([g.square().sum() for g in waveform]).sum()
    dot = torch.stack([(a * b).sum() for a, b in zip(waveform, fingerprint, strict=True)]).sum()
    opposing = dot.clamp_max(0.) / wave_power.clamp_min(1.e-20)
    aligned = [b - opposing * a for a, b in zip(waveform, fingerprint, strict=True)]
    task_power = torch.stack([g.square().sum() for g in aligned]).sum()
    scale = (.5 * (wave_power / task_power.clamp_min(1.e-20)).sqrt()).clamp_max(1.)
    return tuple(a + scale * b for a, b in zip(waveform, aligned, strict=True))


def projected_waveform_objective(waveform, fingerprint, parameters):
    physical_grad = torch.autograd.grad(waveform, parameters, retain_graph=True)
    # The anchor's fingerprint readout does not consume the receive-action estimator.
    task_grad = torch.autograd.grad(fingerprint, parameters, allow_unused=True)
    task_grad = tuple(t if t is not None else torch.zeros_like(w)
                      for w, t in zip(physical_grad, task_grad, strict=True))
    combined = merge_refinement_gradients(physical_grad, task_grad)
    # Retain the objective's scalar value and supply the mixed gradient to the standard trainer.
    surrogate = torch.stack([(p.sub(p.detach()) * grad).sum()
                             for p, grad in zip(parameters, combined, strict=True)]).sum()
    return waveform.detach() + fingerprint.detach() + surrogate


def fingerprint_repair_objective(model, reader, clean, views, receive_signal, labels, floors,
                                 quiet_floors, rows, parameters):
    output, waveform = denoising_terms(model, clean, views, receive_signal, rows)
    chosen = labels[rows]
    target = torch.cat((chosen.repeat(len(views)), chosen[::4]))
    floor = torch.cat((floors[:, rows].flatten(), quiet_floors[rows][::4]))
    gap = decision_gap(reader(output.restored), target)
    violations = (floor - gap).relu().square() * (floor > 0.)
    fingerprint = violations.sum() / (floor > 0.).sum().clamp_min(1)

    return projected_waveform_objective(waveform, fingerprint, parameters)


def refinement_objective(model, reader, clean, views, targets, anchor_scores, rows, *,
                         supervise_edit=False, receive_signal=None, clean_features=None,
                         source_reference=None, repairs=None):
    reference, probabilities = clean[rows], targets[rows]
    observed = views[:, rows].flatten(0, 1)
    quiet = reference[::4]
    output = model.restore(torch.cat((observed, quiet)))
    stages = len(output.restored)
    scores = reader(torch.cat((output.restored, output.first)))
    feature_error = 0.
    if clean_features is not None:
        scores, features = scores
        late_features, early_features = features.split(stages)
        reference_features = clean_features[rows]
        feature_error = (clean_feature_loss(late_features, reference_features) +
                         .35 * clean_feature_loss(early_features, reference_features))
    final, first = scores.split(stages)
    base = anchor_scores[:, rows].flatten(0, 1)
    confidence, label = probabilities.max(-1)
    repeated = label.repeat(2)
    correct = base.argmax(-1) == repeated
    weight = confidence.repeat(2)
    base_margin = clean_class_margin(base, repeated)
    repair_weight, safe = weight * ~correct, weight * correct
    repair_denominator = repair_weight.sum().clamp_min(1.)
    safe_denominator = safe.sum().clamp_min(1.)

    def update_loss(scores):
        noisy, quiet_scores = scores.split((len(observed), len(quiet)))
        margin = clean_class_margin(noisy, repeated)
        repair = (F.softplus(.5 - margin) * repair_weight).sum() / repair_denominator
        degrade = (F.relu(base_margin - .05 - margin).square() * safe).sum() / safe_denominator
        match = distribution_error(noisy, probabilities.repeat(2, 1)).mean()
        quiet_match = distribution_error(quiet_scores, probabilities[::4]).mean()
        return repair + .35 * degrade + .25 * match + quiet_match

    identity = (output.restored[-len(quiet):] - quiet).abs().square().mean()
    objective = update_loss(final) + .35 * update_loss(first) + 2. * identity + feature_error
    if repairs is not None:
        repaired = repairs[:, rows].flatten()
        anchor = output.coarse[:len(observed)].detach()
        correction = source_reference[:, rows].flatten(0, 1) - anchor
        target = bounded_edit_target(anchor, correction)
        objective = objective + waveform_edit_loss(output, target, anchor, len(observed), repaired, repair_only=True)
    if supervise_edit:
        count = len(observed)
        anchor = output.coarse[:count].detach()
        if receive_signal is None:
            waveform_target = projected_clean_target(anchor, reference.repeat(len(views), 1))
        else:
            # Remove the simulated additive error in receiver coordinates.
            correction = receive_signal[:, rows].flatten(0, 1) - observed
            waveform_target = bounded_edit_target(anchor, correction)
        objective = objective + waveform_edit_loss(output, waveform_target, anchor, count)
    return objective
