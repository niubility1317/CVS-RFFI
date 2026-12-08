"""Train private waveform response from independently re-noised source views."""

from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.cric_dura_comparison.io import tensor, write

from .full_packet_views import source_role
from .w24_observation_anchor_run import (
    BATCH, DEVICE, DURA_RUN, EDGE, FIRST_NOISY_UPDATE, SEED, TRAIN_NAMESPACE, VIEWS, WIENER_BALANCED_RUN,
    WIENER_BAND_SUPERVISION_RUN, WIENER_MIDDLE_PHASE_RUN,
    WIENER_JOINT_SHAPE_RUN, WIENER_SHAPE_RUN, WIENER_SPECTRAL_DIRECTION_RUN, as_iq, balanced_backbone,
    bind_redraw_simulator, components, dura_model, exact_shape_parent, fit_observations, joint_shape_backbone,
    phase_backbone, source_contract, source_tools, spectral_backbone, update_budget, variants,
)
from .w24_observation_debias_fit import bias_risk
from .w24_observation_exact_fit import PRIVATE_PANEL_SEED, batch_views, exact_panels, signed_direction_risk
from .w24_observation_residual import (
    NATIVE_FS, WienerBalancedDirectionRefinement, WienerCarrierPriorRefinement,
    WienerJointShapeRefinement, WienerNearPhaseRefinement, WienerOuterPhaseRefinement, WienerPhaseDirectionRefinement,
    WienerPrivateResponseRefinement,
    WienerSplitOuterPhaseRefinement,
    WienerSpectralDirectionRefinement, carrier_band_coordinates, carrier_band_masks, chirp_shape,
    mixed_shape_direction, observation_context, offband_power, private_chirp_edit, private_chirp_geometry,
    protected_outer_split,
)
from .w24_peer_signal_prior import WienerPeerSignalPrior


METRICS = ('parent_private_error_power', 'corrected_private_error_power', 'parent_pair_error_power',
           'corrected_pair_error_power', 'parent_center_error_power', 'corrected_center_error_power')
JOINT_METRICS = ('parent_shape_error_power', 'corrected_shape_error_power', 'parent_pair_error_power',
                 'corrected_pair_error_power', 'parent_center_error_power', 'corrected_center_error_power',
                 'parent_joint_geometry_error', 'corrected_joint_geometry_error')
BALANCED_METRICS = ('learned_private_power', 'learned_shape_power', 'exact_private_power', 'exact_shape_power')
PACKET_METRICS = ('parent_packet_signature_error', 'corrected_packet_signature_error')
BAND_METRICS = ('near_cosine', 'middle_cosine', 'far_cosine', 'learned_middle_power_fraction', 'exact_middle_power_fraction')
MIDDLE_PHASE_METRICS = ('middle_phase_cosine', 'learned_middle_phase_power', 'exact_middle_phase_power')
FULL_PHASE_METRICS = ('full_phase_cosine', 'learned_full_phase_power', 'exact_full_phase_power')
OUTER_PHASE_METRICS = ('outer_phase_cosine', 'learned_outer_phase_power', 'exact_outer_phase_power',
                       'protected_middle_leakage_power', 'chirp_gain_leakage_power')
SPLIT_OUTER_PHASE_METRICS = ('near_phase_cosine', 'far_phase_cosine',
                            'learned_near_phase_power', 'learned_far_phase_power',
                            'exact_near_phase_power', 'exact_far_phase_power')
NEAR_LADDER_METRICS = ('parent_near_response_error', 'corrected_near_response_error', 'near_response_cosine',
                      'outside_near_leakage_power')
PEER_SIGNAL_METRICS = ('peer_signal_error', 'parent_peer_phase_error', 'corrected_peer_phase_error',
                       'peer_phase_cosine', 'peer_phase_gain_leakage')
GEOMETRY_LAGS = (1, 4, 16)


def independent_views(scene, packet):
    primary, reference, redraw = fit_observations(TRAIN_NAMESPACE, scene, packet, redraw=True)
    return primary, redraw, reference


def half_noise_view(primary, reference):
    return reference + .5 * (primary - reference)


@torch.no_grad()
def private_terms(head, dura, raw, reference, *, joint=False, exact_signal=False):
    scale, observed, *_, predicted = observation_context(dura, raw)
    removed, variance = head.parent_terms(observed, predicted)
    baseline = observed - removed
    geometry = private_chirp_geometry(baseline)
    reference = reference / scale
    error = baseline - reference
    target = reference if exact_signal else chirp_shape(error, baseline) if joint else private_chirp_edit(error, *geometry)
    return (observed, predicted, removed, variance), geometry, target, scale


def private_response_risk(frontend, first, second, target_first, target_second, ratio):
    estimate_pair = first - second * ratio
    target_pair = target_first - target_second * ratio
    center = tuple(frontend.aperture(x)[..., :-2 * EDGE] for x in (estimate_pair, target_pair))
    single = (bias_risk(frontend, first, target_first) + bias_risk(frontend, second, target_second)) * .5
    return .55 * single + .45 * bias_risk(frontend, estimate_pair, target_pair) + .35 * signed_direction_risk(*center)


def aperture_geometry(center):
    level = center.abs().square().mean(-1, keepdim=True).clamp_min(1e-8).sqrt()
    normalized = center / level
    return (normalized.abs(), *(normalized[..., lag:] * normalized[..., :-lag].conj() for lag in GEOMETRY_LAGS))


def geometry_mismatch(frontend, reconstructed, reference):
    coordinates = tuple(aperture_geometry(frontend.aperture(x)[..., :-2 * EDGE]) for x in (reconstructed, reference))
    errors = [(estimate - target).abs().square().mean((-2, -1))
              for estimate, target in zip(*coordinates, strict=True)]
    return torch.stack(errors).mean(0)


def coupled_response_risk(frontend, first, second):
    edit_first, target_first, scale_first, base_first = first
    edit_second, target_second, scale_second, base_second = second
    raw_risk = private_response_risk(frontend, edit_first, edit_second, target_first, target_second,
                                     scale_second / scale_first)
    base = torch.cat((base_first, base_second))
    target = base - torch.cat((target_first, target_second))
    actual = base - torch.cat((edit_first, edit_second))
    before = geometry_mismatch(frontend, base, target)
    after = geometry_mismatch(frontend, actual, target)
    return .5 * raw_risk + .5 * (after / (before + 2e-4)).mean()


def shape_power(waveform):
    return waveform.abs().square().mean(-1, keepdim=True)


def branch_direction_risk(frontend, estimate, target):
    center = (frontend.aperture(x)[..., :-2 * EDGE].flatten(-2) for x in (estimate, target))
    return .4 * signed_direction_risk(estimate, target) + .6 * signed_direction_risk(*center)


def balanced_view_risk(frontend, details, target, geometry):
    private, complement, fraction, gain, level = details
    exact_private = private_chirp_edit(target, *geometry)
    exact_complement = target - exact_private
    private_power, complement_power = (shape_power(x) for x in (exact_private, exact_complement))
    total_power = private_power + complement_power
    correct_fraction = (private_power / total_power.clamp_min(1e-12)).clamp(.001, .999)
    joint = mixed_shape_direction(private, complement, correct_fraction)
    direction = (.42 * branch_direction_risk(frontend, private, exact_private)
                 + .42 * branch_direction_risk(frontend, complement, exact_complement)
                 + .16 * branch_direction_risk(frontend, joint, target))

    confidence = total_power / (total_power + 1e-5)
    share_loss = F.smooth_l1_loss(fraction, correct_fraction, beta=.12, reduction='none')
    share_loss = (share_loss * confidence).mean()
    calibrated = mixed_shape_direction(private.detach(), complement.detach(), fraction)
    ideal_gain = (calibrated.detach().conj() * target).real.mean(-1, keepdim=True) / level
    gain_loss = F.smooth_l1_loss(gain, ideal_gain.clamp(0, 2), beta=.15)
    edit = calibrated * gain.clamp(0, 2) * level
    return direction + .75 * share_loss + .35 * gain_loss, edit


def balanced_pair_risk(frontend, first, second):
    first_details, first_target, first_geometry, first_scale, _ = first
    other_details, other_target, other_geometry, other_scale, _ = second
    first_loss, first_edit = balanced_view_risk(frontend, first_details, first_target, first_geometry)
    other_loss, other_edit = balanced_view_risk(frontend, other_details, other_target, other_geometry)
    ratio = other_scale / first_scale
    paired = bias_risk(frontend, first_edit - other_edit * ratio, first_target - other_target * ratio)
    return .5 * (first_loss + other_loss) + .12 * paired


def packet_signature(frontend, waveform):
    center = frontend.aperture(waveform)[..., :-2 * EDGE]
    rms = center.abs().square().mean(-1, keepdim=True).clamp_min(1e-8).sqrt()
    block = (center / rms).unflatten(-1, (6, 64))
    amplitude = block.abs()
    unit_phase = block / amplitude.clamp_min(1e-3)
    features = [amplitude.mean(-1), amplitude.diff(dim=-1).abs().mean(-1)]
    for lag in (2, 8):
        curvature = unit_phase[..., lag:-lag].square() * (unit_phase[..., :-2 * lag] * unit_phase[..., 2 * lag:]).conj()
        confidence = (amplitude[..., :-2 * lag] * amplitude[..., lag:-lag] * amplitude[..., 2 * lag:]).clamp_max(1)
        pooled = (curvature * confidence).sum(-1) / confidence.sum(-1).clamp_min(1e-3)
        features.extend((pooled.real, pooled.imag))
    return torch.stack(features, dim=-1).flatten(1)


def packet_relation_risk(first, second, exact_first, exact_second):
    exact_center = .5 * (exact_first + exact_second)
    origin = exact_center.mean(0)
    scale = exact_center.std(0, unbiased=False).clamp_min(.025)
    x, y, a, b = ((v - origin) / scale for v in (first, second, exact_first, exact_second))
    entries = torch.cat((x, y))
    anchors = torch.cat((a, b))
    point_error = F.smooth_l1_loss(entries, anchors, beta=.5)
    view_error = F.smooth_l1_loss(x - y, a - b, beta=.5)
    view_dist = (x[:, None] - y[None]).square().mean(-1)
    exact_dist = (a[:, None] - b[None]).square().mean(-1)
    different = ~torch.eye(len(x), dtype=torch.bool, device=x.device)
    relation = F.smooth_l1_loss(view_dist[different].log1p(), exact_dist[different].log1p(), beta=.25)
    return .50 * point_error + .20 * view_error + .30 * relation


def packet_geometry_risk(frontend, first, second):
    descriptors, targets = [], []
    for details, target, _, _, baseline in (first, second):
        private, complement, fraction, gain, level = details
        edit = mixed_shape_direction(private, complement, fraction) * gain.clamp(0, 2) * level
        descriptors.append(packet_signature(frontend, baseline - edit))
        targets.append(packet_signature(frontend, baseline - target))
    return .60 * balanced_pair_risk(frontend, first, second) + .70 * packet_relation_risk(*descriptors, *targets)


def band_agreement(estimate, target, baseline, chirp):
    estimate, target, reference = (torch.fft.fft(x.unflatten(-1, (8, len(chirp))) * chirp.conj(), norm='ortho')
                                   for x in (estimate, target, baseline))
    masks = torch.stack(carrier_band_masks(reference), dim=1)
    products = (estimate.abs().square(), target.abs().square(), (estimate.conj() * target).real)
    learned, exact, inner = ((field[:, None] * masks).mean((-2, -1)) for field in products)
    norm = learned.clamp_min(1e-12).sqrt() * exact.clamp_min(1e-12).sqrt()
    return (inner / norm).clamp(-1, 1), learned, exact


def band_fractions(power):
    return power / power.sum(-1, keepdim=True).clamp_min(1e-12)


def band_direction_risk(chirp, details, target, baseline):
    private, complement, fraction, _, _ = details
    direction = mixed_shape_direction(private, complement, fraction)
    cosine, learned, exact = band_agreement(direction, target, baseline, chirp)
    evidence = exact / (exact + 1e-5)
    weights = evidence * exact.new_tensor([.25, .50, .25])
    angle = ((1 - cosine) * weights).sum() / weights.sum().clamp_min(1e-8)
    shares = F.smooth_l1_loss(band_fractions(learned), band_fractions(exact), beta=.10, reduction='none')
    return angle + .35 * (shares * weights).sum() / weights.sum().clamp_min(1e-8)


def band_supervision_risk(frontend, chirp, first, second):
    view_losses = [band_direction_risk(chirp, details, target, base) for details, target, _, _, base in (first, second)]
    return .60 * balanced_pair_risk(frontend, first, second) + .60 * torch.stack(view_losses).mean()


def carrier_prior_view(head, inputs, target, scale, *, supervise_prior=True):
    observed, _, removed, log_variance = inputs
    base = observed - removed
    edit, prior, variance, order, factor = head.correction(observed, removed, log_variance)
    view = edit, target, scale, base
    if not supervise_prior:
        return view, scale.new_zeros(())
    exact = head.spectrum(base - target).gather(-1, order) / factor
    likelihood = (prior - exact).abs().square() / variance + (variance / head.refinement.variance_floor).log()
    hz = torch.fft.fftfreq(exact.shape[-1], d=1 / NATIVE_FS, device=exact.device).abs()
    near = (hz >= 2_000) & (hz <= 8_000)
    middle = (hz > 8_000) & (hz <= 32_000)
    far = hz > 32_000
    prior_risk = (.25 * likelihood[..., near].mean() + .5 * likelihood[..., middle].mean()
                  + .25 * likelihood[..., far].mean())
    return view, prior_risk


def carrier_prior_pair_risk(frontend, first, second):
    return .92 * coupled_response_risk(frontend, first[0], second[0]) + .04 * (first[1] + second[1])


def peer_signal_prior_view(head, inputs, reference, scale):
    baseline = inputs[0] - inputs[2]
    edit, prior, uncertainty, frame, raw_blend, proposal = head.correction(*inputs)
    target = head.phase_target(baseline - reference, baseline)
    aligned_reference = head.dechirp(reference) / frame
    likelihood = (prior - aligned_reference).abs().square() / uncertainty + (uncertainty / .015).log()
    gain_loss = peer_signal_gate_risk(raw_blend, head.phase_target(proposal, baseline), target)
    return (edit, target, scale, baseline), likelihood.mean(), gain_loss


def peer_signal_gate_risk(raw, proposal, target):
    # Supervise the pre-clamp value so an over-negative initialization can
    # recover even while the deployed correction is exactly zero.
    with torch.no_grad():
        power = proposal.abs().square()
        optimal = ((proposal.conj() * target).real / power.clamp_min(1e-10)).clamp(0, 1)
        weight = (power / power.mean(-1, keepdim=True).clamp_min(1e-8)).clamp_max(4)
    return (weight * F.smooth_l1_loss(raw, optimal, beta=.15, reduction='none')).mean()


def peer_signal_prior_risk(frontend, first, second):
    reconstruction = coupled_response_risk(frontend, first[0], second[0])
    return .9 * reconstruction + .05 * (first[1] + second[1]) + .075 * (first[2] + second[2])


def phase_direction_view(head, inputs, geometry, target, scale):
    observed, _, removed, _ = inputs
    direction, gain, level = head.phase_terms(*inputs, geometry=geometry)
    target = head.project_phase(target, observed - removed)
    return direction, gain, level, target, scale


def phase_direction_pair_risk(frontend, first, second, *, calibrate_aperture=False):
    losses, edits = [], []
    for direction, gain, level, target, _ in (first, second):
        if calibrate_aperture:
            optimal = aperture_calibrated_gain(frontend, direction * level, target)
        else:
            optimal = ((direction.detach().conj() * target).real.mean(-1, keepdim=True) / level).clamp(0, 2)
        direction_loss = branch_direction_risk(frontend, direction, target)
        gain_loss = F.smooth_l1_loss(gain, optimal, beta=.10)
        edit = direction * gain.clamp(0, 2) * level
        losses.append(.70 * direction_loss + .50 * gain_loss + .25 * bias_risk(frontend, edit, target))
        edits.append(edit)
    ratio = second[-1] / first[-1]
    paired = bias_risk(frontend, edits[0] - edits[1] * ratio, first[3] - second[3] * ratio)
    return .5 * (losses[0] + losses[1]) + .15 * paired


@torch.no_grad()
def aperture_calibrated_gain(frontend, estimate, target):
    visible = tuple(frontend.aperture(x)[..., :-2 * EDGE].flatten(1) for x in (estimate, target))
    inner = lambda a, b: (a.conj() * b).real.mean(-1, keepdim=True)
    cross = .35 * inner(estimate, target) + .65 * inner(*visible)
    power = .35 * inner(estimate, estimate) + .65 * inner(visible[0], visible[0])
    return (cross / power.clamp_min(1e-12)).clamp(0, 2)


def split_phase_direction_view(head, inputs, geometry, target, scale):
    observed, _, removed, _ = inputs
    baseline = observed - removed
    directions, gains, level = head.split_phase_terms(*inputs, geometry=geometry)
    target = head.project_phase(target, baseline)
    return directions, gains, level, protected_outer_split(target, baseline, head.chirp), scale


def split_phase_direction_pair_risk(frontend, first, second):
    losses, combined_edits, combined_targets = [], [], []
    for directions, gains, level, targets, _ in (first, second):
        losses_by_band, edits = [], []
        for direction, gain, target, weight in zip(directions, gains.split(1, dim=-1), targets,
                                                   (.55, .35, .10), strict=True):
            optimal = aperture_calibrated_gain(frontend, direction * level, target)
            direction_loss = branch_direction_risk(frontend, direction, target)
            gain_loss = F.smooth_l1_loss(gain, optimal, beta=.10)
            losses_by_band.append(weight * (.70 * direction_loss + .50 * gain_loss))
            edits.append(direction * gain.clamp(0, 2) * level)
        combined_edits.append(sum(edits))
        combined_targets.append(sum(targets))
        losses.append(sum(losses_by_band) + .25 * bias_risk(frontend, combined_edits[-1], combined_targets[-1]))
    ratio = second[-1] / first[-1]
    paired = bias_risk(frontend, combined_edits[0] - combined_edits[1] * ratio,
                       combined_targets[0] - combined_targets[1] * ratio)
    return .5 * (losses[0] + losses[1]) + .15 * paired


def balanced_estimate(head, features, indices):
    observed, predicted, removed, variance, unit, axis, inverse, target, scale = (x[indices] for x in features)
    geometry = unit, axis, inverse
    details = head.directions_and_dose(observed, predicted, removed, variance, geometry=geometry)
    return details, target, geometry, scale, observed - removed


def paired_estimate(head, features, indices):
    observed, predicted, removed, variance, unit, axis, inverse, target, scale = (x[indices] for x in features)
    edit = head.removed_delta(observed, predicted, removed, variance, geometry=(unit, axis, inverse))
    return edit, target, scale, observed - removed


def carrier_prior_estimate(head, features, indices, *, supervise_prior):
    observed, predicted, removed, variance, _, _, _, target, scale = (x[indices] for x in features)
    return carrier_prior_view(head, (observed, predicted, removed, variance), target, scale,
                              supervise_prior=supervise_prior)


def phase_direction_estimate(head, features, indices, view):
    return view(head, *phase_inputs(features, indices))


def phase_inputs(features, indices):
    observed, predicted, removed, variance, unit, axis, inverse, target, scale = (x[indices] for x in features)
    return (observed, predicted, removed, variance), (unit, axis, inverse), target, scale


def near_noise_response(head, primary_frame, primary, weaker, scale_ratio):
    """Compare predicted edit and measured change in the same primary phase frame."""
    differences = (full - weak * scale_ratio for full, weak in zip(primary, weaker, strict=True))
    return tuple(head.project_phase(chirp_shape(change, primary_frame), primary_frame) for change in differences)


def ladder_response(head, threshold, primary, weaker, primary_probe, weaker_probe):
    def gated(terms, probe):
        inputs, _, _, _ = terms
        observed, _, removed, _ = inputs
        direction, gain, level, _, _ = probe
        active = (offband_power(observed) > threshold)[:, None]
        edit = direction * gain.clamp(0, 2) * level
        return torch.where(active, edit, 0), observed - torch.where(active, removed, 0)

    full, weak = gated(primary, primary_probe), gated(weaker, weaker_probe)
    return near_noise_response(head, full[1], full, weak, weaker[-1] / primary[-1])


@torch.no_grad()
def private_holdout(head, dura, threshold, frontend, observations, *, joint=False, balanced=False,
                    packet_geometry=False, measure_bands=False, phase_direction=False, outer_phase=False,
                    split_outer_phase=False, near_noise_ladder=False, peer_signal_prior=False):
    moments = []
    for primary, redraw, reference in observations:
        values = []
        for view, raw in enumerate((primary, redraw)):
            terms = private_terms(head, dura, raw, reference, joint=joint)
            inputs, geometry, target, scale = terms
            active = (offband_power(inputs[0]) > threshold)[:, None]
            if peer_signal_prior:
                edit, prior, _, frame, *_ = head.correction(*inputs)
            else:
                edit = head.removed_delta(*inputs, geometry=geometry)
            correction = torch.where(active, edit, 0)
            feasible_edit = torch.where(active, target, 0)
            baseline = inputs[0] - torch.where(active, inputs[2], 0)
            error = baseline - reference / scale
            values.append((feasible_edit, feasible_edit - correction, error, error - correction, scale))
            if joint and view == 0:
                feasible = baseline - feasible_edit
                shape_errors = [geometry_mismatch(frontend, x, feasible) for x in (baseline, baseline - correction)]
            if balanced and view == 0:
                edits = (private_chirp_edit(correction, *geometry), correction,
                         private_chirp_edit(feasible_edit, *geometry), feasible_edit)
                balanced_power = [shape_power(x).squeeze(-1) for x in edits]
            if packet_geometry and view == 0:
                target_signature = packet_signature(frontend, baseline - feasible_edit)
                signature_errors = [(packet_signature(frontend, x) - target_signature).square().mean(-1)
                                    for x in (baseline, baseline - correction)]
            if peer_signal_prior and view == 0:
                exact = reference / scale
                shaped = head.phase_target(error, baseline)
                restored_prior = (prior * frame * head.chirp).flatten(-2)
                errors = (restored_prior - exact, shaped, shaped - correction)
                peer_errors = [frontend.aperture(x)[..., :-2 * EDGE].abs().square().mean((-2, -1)) for x in errors]
                inner = (correction.conj() * shaped).real.mean(-1)
                norm = (correction.abs().square().mean(-1) * shaped.abs().square().mean(-1)).sqrt()
                leakage = (correction * baseline.conj()).unflatten(-1, (8, -1)).mean(-1)
                peer_metrics = (*peer_errors, (inner / norm.clamp_min(1e-12)).clamp(-1, 1),
                                leakage.abs().square().mean(-1))
            if measure_bands and view == 0:
                direction, learned_power, exact_power = band_agreement(correction, feasible_edit, baseline, head.chirp)
                band_metrics = (*direction.unbind(-1), band_fractions(learned_power)[:, 1],
                                band_fractions(exact_power)[:, 1])
            if phase_direction and view == 0:
                phase_target = head.project_phase(feasible_edit, baseline)
                learned_phase, exact_phase = (x.abs().square().mean(-1) for x in (correction, phase_target))
                cosine = (correction.conj() * phase_target).real.mean(-1)
                cosine = cosine / (learned_phase.sqrt() * exact_phase.sqrt()).clamp_min(1e-12)
                phase_metrics = (cosine.clamp(-1, 1), learned_phase, exact_phase)
                if outer_phase:
                    spectrum, (near, middle, _) = carrier_band_coordinates(correction, baseline, head.chirp)
                    middle_leakage = (spectrum * middle).abs().square().mean((-2, -1))
                    inner = (correction * baseline.conj()).unflatten(-1, spectrum.shape[-2:]).mean(-1)
                    phase_metrics += (middle_leakage, inner.abs().square().mean(-1))
                if split_outer_phase:
                    actual, ideal = (protected_outer_split(x, baseline, head.chirp)[:2] for x in
                                     (correction, phase_target))
                    observed_power, ideal_power = ([x.abs().square().mean(-1) for x in parts] for parts in (actual, ideal))
                    signed = [(a.conj() * b).real.mean(-1) / (p.sqrt() * q.sqrt()).clamp_min(1e-12)
                              for a, b, p, q in zip(actual, ideal, observed_power, ideal_power, strict=True)]
                    phase_metrics += (*[x.clamp(-1, 1) for x in signed], *observed_power, *ideal_power)
                if near_noise_ladder:
                    weaker = private_terms(head, dura, half_noise_view(raw, reference), reference, joint=joint)
                    probes = (phase_direction_view(head, *t) for t in (terms, weaker))
                    response, truth = ladder_response(head, threshold, terms, weaker, *probes)
                    windows = (frontend.aperture(x)[..., :-2 * EDGE] for x in (truth, truth - response))
                    angle = (response.conj() * truth).real.mean(-1)
                    dot_norm = (response.abs().square().mean(-1) * truth.abs().square().mean(-1)).sqrt()
                    outside_near = (spectrum * ~near).abs().square().mean((-2, -1))
                    phase_metrics += (*(w.abs().square().mean((-2, -1)) for w in windows),
                                      (angle / dot_norm.clamp_min(1e-12)).clamp(-1, 1), outside_near)
        before, after = values
        ratio = after[-1] / before[-1]
        pair = tuple(x - y * ratio for x, y in zip(before[:2], after[:2], strict=True))
        errors = (*before[:2], *pair, *before[2:4])
        power = [frontend.aperture(x)[..., :-2 * EDGE].abs().square().mean((-2, -1)) for x in errors]
        if joint:
            power.extend(shape_errors)
        if balanced:
            power.extend(balanced_power)
        if packet_geometry:
            power.extend(signature_errors)
        if measure_bands:
            power.extend(band_metrics)
        if phase_direction:
            power.extend(phase_metrics)
        if peer_signal_prior:
            power.extend(peer_metrics)
        moments.extend(torch.stack(power, dim=-1).tolist())
    values = np.asarray(moments)
    if not np.isfinite(values).all():
        raise ValueError('Private response holdout metrics must be finite')
    return dict(n=len(values), mean_center_power=values.mean(0).tolist(),
                median_center_power=np.median(values, axis=0).tolist())


def fit_private_response(rt):
    root, source = (Path(rt[key]) for key in ('run_root', 'source_root'))
    contract = source_contract(source)
    data, rx, ids, _ = source_role(source, contract, 'U_s')
    balanced = rt.get('balanced_directions', False)
    joint = rt.get('joint_shape_geometry', False)
    packet_geometry = rt.get('packet_geometry', False)
    spectral = rt.get('spectral_directions', False)
    band_supervision = rt.get('band_supervision', False)
    middle_phase = rt.get('middle_phase', False)
    full_phase = rt.get('full_phase', False)
    outer_phase = rt.get('outer_phase', False)
    split_outer_phase = rt.get('split_outer_phase', False)
    near_noise_ladder = rt.get('near_noise_ladder', False)
    phase_direction = middle_phase or full_phase or outer_phase
    carrier_prior = rt.get('carrier_prior', False)
    peer_signal_prior = rt.get('peer_signal_prior', False)
    fixed_carrier_prior = rt.get('fixed_carrier_prior', False)
    full_shape = joint or balanced
    warm_direction = packet_geometry or spectral
    load = spectral_backbone if band_supervision else balanced_backbone if warm_direction else (
        joint_shape_backbone if balanced else exact_shape_parent
    )
    if outer_phase:
        backbone, threshold = phase_backbone(rt, contract)
    elif phase_direction:
        backbone, threshold = spectral_backbone(rt, contract, band_trained=True)
    else:
        backbone, threshold = load(rt, contract)
    parent = backbone.parent if balanced and not outer_phase else backbone
    if not 0 < threshold < 1:
        raise ValueError('The frozen R31 source gate is invalid')
    torch.manual_seed(SEED)
    constructor = (WienerPeerSignalPrior if peer_signal_prior else
                   WienerCarrierPriorRefinement if carrier_prior else
                   WienerSpectralDirectionRefinement if spectral else WienerBalancedDirectionRefinement if balanced
                   else WienerJointShapeRefinement if joint
                   else WienerPrivateResponseRefinement)
    head = (WienerNearPhaseRefinement(backbone) if near_noise_ladder
            else WienerSplitOuterPhaseRefinement(backbone) if split_outer_phase
            else WienerOuterPhaseRefinement(backbone) if outer_phase
            else WienerPhaseDirectionRefinement(backbone, full_band=full_phase) if phase_direction
            else constructor(backbone)).to(DEVICE)
    phase_view = split_phase_direction_view if split_outer_phase else phase_direction_view
    phase_risk = split_phase_direction_pair_risk if split_outer_phase else phase_direction_pair_risk
    if near_noise_ladder:
        phase_risk = partial(phase_risk, calibrate_aperture=True)
    dura = dura_model(Path(rt['dura_parent']), contract, DEVICE).eval().requires_grad_(False)
    frontend, _ = source_tools(rt, DEVICE)
    frontend.requires_grad_(False)
    panels, holdout, cal_count = exact_panels(rx, private=True)

    i = panels[-1, 0]
    packet = ids[i], rx[i], data[i]
    original, exact = components(TRAIN_NAMESPACE, VIEWS[-1], packet)
    bind_redraw_simulator(rt['release_root'])
    primary, redraw, reference = independent_views(VIEWS[-1], packet)
    if not (np.array_equal(primary, original) and np.array_equal(reference, exact)
            and not np.array_equal(primary, redraw) and not np.allclose((primary + redraw) * .5, reference)):
        raise ValueError('Fresh noise must keep the real primary and clean reference without reusing its draw')
    raw, other, quiet = (as_iq(x[None]) for x in (primary, redraw, reference))
    with torch.no_grad():
        first, second = (private_terms(head, dura, x, quiet, joint=full_shape, exact_signal=peer_signal_prior)
                         for x in (raw, other))
        initial = [head.removed_delta(*x[0], geometry=x[1]) for x in (first, second)]
        outputs, _ = variants(raw, head, dura, threshold, phase_anchor=True)
        expected, _ = variants(raw, parent, dura, threshold, phase_anchor=True)
        if phase_direction:
            probes = [phase_view(head, *terms) for terms in (first, second)]
            risk = phase_risk(frontend, *probes)
            if near_noise_ladder:
                half = half_noise_view(raw, quiet)
                weaker = private_terms(head, dura, half, quiet, joint=full_shape)
                response, target = ladder_response(head, threshold, first, weaker, probes[0], phase_view(head, *weaker))
                if (torch.equal(half, raw) or torch.equal(half, quiet) or not target.abs().amax() > 0
                        or not torch.isfinite(target).all() or torch.count_nonzero(response)):
                    raise ValueError('Real near phase ladder must have a finite, nonzero target and zero initial edit')
        elif balanced:
            probes = tuple((head.directions_and_dose(*t[0], geometry=t[1]), t[2], t[1], t[3], t[0][0] - t[0][2])
                           for t in (first, second))
            risk = balanced_pair_risk(frontend, *probes)
            if band_supervision:
                risk = band_supervision_risk(frontend, head.chirp, *probes)
            if packet_geometry:
                signature = packet_signature(frontend, raw)
                if signature.shape != (1, 288) or not signature.isfinite().all():
                    raise ValueError('Real source packet signature must have finite W24 coefficients')
        elif carrier_prior:
            probes = [carrier_prior_view(head, terms[0], terms[2], terms[3]) for terms in (first, second)]
            risk = carrier_prior_pair_risk(frontend, *probes)
        elif peer_signal_prior:
            probes = [peer_signal_prior_view(head, terms[0], terms[2], terms[3]) for terms in (first, second)]
            risk = peer_signal_prior_risk(frontend, *probes)
        elif joint:
            probes = tuple((edit, terms[2], terms[3], terms[0][0] - terms[0][2])
                           for edit, terms in zip(initial, (first, second), strict=True))
            risk = coupled_response_risk(frontend, *probes)
        else:
            risk = private_response_risk(frontend, *initial, first[2], second[2], second[3] / first[3])
        if (not risk.isfinite() or not risk > 0 or any(torch.count_nonzero(x) for x in initial)
                or any(not x.isfinite().all() or not torch.equal(x, y) for x, y in zip(outputs, expected, strict=True))):
            reference_name = 'R55' if outer_phase else 'R31'
            raise ValueError(f'Real private-response smoke must reproduce {reference_name} and have a finite nonzero teacher')
    write(root / 'smoke.json', dict(status='PASS', source_role='U_s', target_reads=0,
                                    r31_initial_parity=not outer_phase, r55_initial_parity=outer_phase,
                                    independent_student_noise=True, joint_shape_geometry=joint, balanced_directions=balanced,
                                    packet_geometry=packet_geometry, spectral_directions=spectral,
                                    band_supervision=band_supervision, middle_phase=middle_phase, full_phase=full_phase,
                                    outer_phase=outer_phase, split_outer_phase=split_outer_phase,
                                    near_noise_ladder=near_noise_ladder,
                                    peer_signal_prior=peer_signal_prior,
                                    carrier_prior=carrier_prior,
                                    fixed_carrier_prior=fixed_carrier_prior))
    print('OBSERVATION_PRIVATE_RESPONSE_SMOKE PASS', flush=True)
    if fixed_carrier_prior:
        head.refinement.use_fixed_blend()

    primary_cache, redraw_cache, weaker_cache = [], [], []
    with ThreadPoolExecutor(max_workers=6) as pool:
        for scene, rows in zip(VIEWS, panels, strict=True):
            for raw, other, reference in batch_views(data, ids, rx, rows, scene, pool, view_builder=independent_views):
                for view, cache in ((raw, primary_cache), (other, redraw_cache)):
                    inputs, geometry, target, scale = private_terms(
                        head, dura, view, reference, joint=full_shape, exact_signal=peer_signal_prior,
                    )
                    cache.append((*inputs, *geometry, target, scale))
                if near_noise_ladder:
                    inputs, geometry, target, scale = private_terms(
                        head, dura, half_noise_view(raw, reference), reference, joint=full_shape,
                    )
                    weaker_cache.append((*inputs, *geometry, target, scale))
            print('OBSERVATION_PRIVATE_RESPONSE_CACHE', scene, len(rows), flush=True)
    primary_values = tuple(torch.cat(x) for x in zip(*primary_cache, strict=True))
    del primary_cache
    redraw_values = tuple(torch.cat(x) for x in zip(*redraw_cache, strict=True))
    del redraw_cache
    weaker_values = tuple(torch.cat(x) for x in zip(*weaker_cache, strict=True))
    del weaker_cache
    steps, width = update_budget(rt), panels.shape[1]
    rng = np.random.default_rng(PRIVATE_PANEL_SEED + 1)
    learning_rate = 8e-5 if band_supervision or phase_direction else 1e-4 if balanced else 2e-4
    optimizer = torch.optim.AdamW(head.refinement.parameters(), lr=learning_rate, weight_decay=1e-4)
    for step in range(1, steps + 1):
        scene = (step - 1) % len(VIEWS)
        indices = tensor(rng.choice(width, BATCH, replace=False).astype(np.int64) + width * scene, DEVICE)
        if near_noise_ladder:
            primary, redraw, weaker = (phase_inputs(cache, indices)
                                        for cache in (primary_values, redraw_values, weaker_values))
            first, second, half = (phase_view(head, *terms) for terms in (primary, redraw, weaker))
            response, target = ladder_response(head, threshold, primary, weaker, first, half)
            loss = .5 * (phase_risk(frontend, first, second) + phase_risk(frontend, first, half))
            loss = loss + .60 * bias_risk(frontend, response, target)
        elif phase_direction:
            views = [phase_direction_estimate(head, cache, indices, phase_view) for cache in (primary_values, redraw_values)]
            loss = phase_risk(frontend, *views)
        elif carrier_prior:
            views = [carrier_prior_estimate(head, cache, indices, supervise_prior=scene != 0)
                     for cache in (primary_values, redraw_values)]
            loss = carrier_prior_pair_risk(frontend, *views)
        elif peer_signal_prior:
            first, second = (phase_inputs(cache, indices) for cache in (primary_values, redraw_values))
            views = [peer_signal_prior_view(head, terms[0], terms[2], terms[3]) for terms in (first, second)]
            loss = peer_signal_prior_risk(frontend, *views)
        else:
            estimate = balanced_estimate if balanced else paired_estimate
            first = estimate(head, primary_values, indices)
            second = estimate(head, redraw_values, indices)
            if band_supervision:
                loss = band_supervision_risk(frontend, head.chirp, first, second)
            elif packet_geometry:
                loss = packet_geometry_risk(frontend, first, second)
            elif balanced:
                loss = balanced_pair_risk(frontend, first, second)
            elif joint:
                loss = coupled_response_risk(frontend, first, second)
            else:
                loss = private_response_risk(frontend, first[0], second[0], first[1], second[1], second[2] / first[2])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(head.refinement.parameters(), 1., error_if_nonfinite=True)
        if step == FIRST_NOISY_UPDATE and not grad > 0:
            raise ValueError('First noisy paired private target must produce nonzero gradients')
        optimizer.step()
        if carrier_prior and not fixed_carrier_prior:
            head.refinement.project_blend()
        if step <= FIRST_NOISY_UPDATE or step % 320 == 0:
            print('OBSERVATION_PRIVATE_RESPONSE_UPDATE', step, float(loss.detach()), flush=True)

    del primary_values, redraw_values, weaker_values
    with (root / 'observation-anchor.pt').open('xb') as stream:
        torch.save(head.refinement.state_dict(), stream)
    measure_bands = band_supervision or carrier_prior
    with ThreadPoolExecutor(max_workers=6) as pool:
        scores = {scene: private_holdout(head, dura, threshold, frontend, batch_views(
            data, ids, rx, holdout, scene, pool, view_builder=independent_views,
        ), joint=full_shape, balanced=balanced, packet_geometry=packet_geometry,
                      measure_bands=measure_bands, phase_direction=phase_direction, outer_phase=outer_phase,
                      split_outer_phase=split_outer_phase, near_noise_ladder=near_noise_ladder,
                      peer_signal_prior=peer_signal_prior)
                  for scene in (VIEWS[0], VIEWS[1], VIEWS[-1])}
    metrics = (*JOINT_METRICS, *BALANCED_METRICS) if balanced else JOINT_METRICS if joint else METRICS
    if packet_geometry:
        metrics = (*metrics, *PACKET_METRICS)
    if measure_bands:
        metrics = (*metrics, *BAND_METRICS)
    if phase_direction:
        phase_names = OUTER_PHASE_METRICS if outer_phase else FULL_PHASE_METRICS if full_phase else MIDDLE_PHASE_METRICS
        metrics = (*metrics, *phase_names)
    if split_outer_phase:
        metrics = (*metrics, *SPLIT_OUTER_PHASE_METRICS)
    if near_noise_ladder:
        metrics = (*metrics, *NEAR_LADDER_METRICS)
    if peer_signal_prior:
        metrics = (*metrics, *PEER_SIGNAL_METRICS)
    write(root / 'source-u-holdout.json', dict(source_role='U_s', target_reads=0, metrics=list(metrics), by_scene=scores))
    write(root / 'fit.json', dict(status='SOURCE_FROZEN', seed=SEED, steps=steps, threshold=threshold,
          source_role='U_s', physical_packets=int(panels.size), clean_calibration=cal_count, calibration_reused=True,
          heldout_packets=len(holdout), student_views=3 if near_noise_ladder else 2, independent_student_noise=True,
          near_noise_ladder=near_noise_ladder, matched_noise_amplitude=.5 if near_noise_ladder else None,
          peer_signal_prior=peer_signal_prior,
          parameters=sum(p.numel() for p in head.parameters()),
          trainable_parameters=sum(p.numel() for p in head.refinement.parameters() if p.requires_grad),
          target_reads=0, F_reads=0, TX_reads=0, V_reads=0, source_contract=contract['protocol'], parent=DURA_RUN,
          paired_identity=True, peer_reference=True, expanded_peer=True, center_phase=True, noise_redraw=True,
          wiener_exact_shape=True, exact_shape_parent=WIENER_SHAPE_RUN, private_response=not full_shape,
          joint_shape_geometry=joint, balanced_directions=balanced, packet_geometry=packet_geometry,
          spectral_directions=spectral, band_supervision=band_supervision, carrier_prior=carrier_prior,
          middle_phase=middle_phase, full_phase=full_phase, outer_phase=outer_phase, split_outer_phase=split_outer_phase,
          fixed_carrier_prior=fixed_carrier_prior,
          carrier_blend=float(head.refinement.blend.detach().clamp(0, 1)) if carrier_prior else None,
          balanced_parent=WIENER_MIDDLE_PHASE_RUN if outer_phase else WIENER_BAND_SUPERVISION_RUN if phase_direction
          else WIENER_SPECTRAL_DIRECTION_RUN if band_supervision else WIENER_BALANCED_RUN if warm_direction
          else WIENER_JOINT_SHAPE_RUN if balanced else None))
