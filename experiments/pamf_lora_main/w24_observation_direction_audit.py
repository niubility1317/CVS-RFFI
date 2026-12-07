"""Diagnose LoRa edits by separating useful direction and transverse error."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path, PurePosixPath

import numpy as np
import torch

if not __package__:
    from experiments import pamf_lora_main

    pamf_lora_main.__path__.append(str(Path(__file__).resolve().parent))
    __package__ = 'experiments.pamf_lora_main'

from experiments.cric_dura_comparison.io import read, write

from .data import SOURCE, VIEWS
from .full_packet_views import native
from .runner import activate
from .w24_factor_audit import AUG_RUN, panel
from .w24_native_full import DATA_RUN, W24_RUN
from .w24_native_training import DURA_RUN
from .w24_observation_anchor_run import (
    PEER_WIENER_RUN, WIENER_BALANCED_RUN, WIENER_BAND_SUPERVISION_RUN, WIENER_COMPLEX_RUN, WIENER_DEBIAS_RUN, WIENER_EXACT_PEER_RUN,
    WIENER_FACTORIZED_RUN, WIENER_FULL_PHASE_RUN, WIENER_JOINT_SHAPE_RUN, WIENER_MIDDLE_PHASE_RUN,
    WIENER_OUTER_PHASE_RUN, WIENER_PACKET_GEOMETRY_RUN, WIENER_PHASE_RUN, WIENER_SPLIT_OUTER_PHASE_RUN,
    WIENER_PRIVATE_RESPONSE_RUN, WIENER_SHAPE_RUN, WIENER_SPECTRAL_DIRECTION_RUN,
    bind_redraw_simulator, direction_backbone, frozen, joint_shape_backbone, outer_phase_backbone,
    phase_backbone, spectral_backbone,
)
from .w24_observation_averaging_audit import BIAS_DRAWS, bias_observations
from .w24_observation_context_audit import SCENES, score
from .w24_observation_private_fit import packet_signature
from .w24_observation_residual import (
    CHIRP_POINTS, carrier_band_coordinates, chirp_shape, coherent_chirp_edit, gain_free_band,
    keep_low_noise, middle_phase_edit, mixed_shape_direction, observation_context, offband_power,
    private_chirp_edit, private_chirp_geometry, protected_outer_edit, protected_outer_phase, protected_outer_split,
    split_local_quadrature,
)
from .w24_observation_residual_source import BATCH, WAVEFORM_NAMESPACE, as_iq, class_ids, components, dispatch
from .w24_packet_reconstruction import source_tools
from .w24_wide_transfer import TRAIN_RUN


RUN = '20261208-diagnostic-lora-dura-exact-peer-direction-s2026112559-r01'
FACTORIZED_AUDIT_RUN = '20261208-diagnostic-lora-dura-factorized-attribution-s2026112559-r01'
PRIVATE_AUDIT_RUN = '20261208-diagnostic-lora-dura-private-shape-ceiling-s2026112559-r01'
JOINT_AUDIT_RUN = '20261208-diagnostic-lora-dura-joint-shape-dose-s2026112559-r01'
BALANCED_AUDIT_RUN = '20261208-diagnostic-lora-dura-balanced-direction-dose-s2026112559-r01'
PACKET_AUDIT_RUN = '20261208-diagnostic-lora-dura-packet-signature-span-s2026112559-r01'
SPECTRAL_AUDIT_RUN = '20261208-diagnostic-lora-dura-spectral-band-complements-s2026112559-r01'
BAND_SWAP_RUN = '20261208-diagnostic-lora-dura-middle-band-swap-s2026112559-r01'
MIDDLE_QUADRATURE_RUN = '20261208-diagnostic-lora-dura-middle-quadrature-s2026112559-r01'
PHASE_SPAN_RUN = '20261208-diagnostic-lora-dura-r31-phase-span-s2026112559-r01'
PHASE_EXCHANGE_RUN = '20261208-diagnostic-lora-dura-learned-phase-band-exchange-s2026112559-r01'
OUTER_SPLIT_RUN = '20261208-diagnostic-lora-dura-protected-outer-band-split-s2026112559-r01'
SPLIT_EXCHANGE_RUN = '20261208-diagnostic-lora-dura-split-outer-direction-exchange-s2026112559-r01'
OUTER_REDRAW_RUN = '20261208-diagnostic-lora-dura-outer-redraw-bias-s2026112559-r02'
MODES = ('direct', 'exact_noise', 'shape_parent', 'learned', 'half_learned',
         'oracle_aligned_only', 'oracle_transverse_only', 'half_exact_shape', 'exact_shape')
METRICS = ('learned_edit_power', 'aligned_edit_power', 'transverse_edit_power',
           'oracle_edit_power', 'error_after_learned', 'error_after_aligned', 'error_after_half_learned')
FACTORIZED_MODES = ('direct', 'exact_noise', 'r35', 'learned', 'learned_common_only', 'learned_private_only',
                    'matched_exact_common', 'matched_exact_private', 'exact_shape')
FACTORIZED_METRICS = ('learned_common_power', 'learned_private_power', 'oracle_common_power', 'oracle_private_power',
                      'matched_common_power', 'matched_private_power')
PRIVATE_MODES = ('direct', 'exact_noise', 'r31', 'learned', 'matched_exact_private', 'half_exact_private',
                 'exact_private', 'exact_excluded_shape', 'exact_shape')
PRIVATE_METRICS = ('learned_private_power', 'matched_private_power', 'oracle_private_power', 'oracle_excluded_power',
                   'oracle_shape_power', 'oracle_private_residual_power')
JOINT_MODES = ('direct', 'exact_noise', 'r31', 'learned', 'matched_directions', 'matched_allocation',
               'matched_joint', 'half_exact_shape', 'exact_shape')
JOINT_METRICS = ('learned_power', 'matched_directions_power', 'matched_allocation_power', 'matched_joint_power',
                 'oracle_power', 'learned_private_power', 'oracle_private_power')
BALANCED_MODES = ('direct', 'exact_noise', 'r31', 'learned', 'r42', 'learned_at_r42_dose',
                  'exact_at_learned_dose', 'exact_at_r42_dose', 'exact_shape')
BALANCED_METRICS = ('learned_power', 'r42_power', 'learned_at_r42_power', 'exact_at_learned_power',
                    'exact_at_r42_power', 'exact_shape_power', 'r44_cosine', 'r42_cosine')
PACKET_MODES = ('direct', 'exact_noise', 'r31', 'learned', 'signature_shape', 'remaining_shape',
                'matched_signature_shape', 'matched_remaining_shape', 'exact_shape')
PACKET_METRICS = ('learned_power', 'signature_power', 'remaining_power', 'exact_shape_power',
                  'matched_signature_power', 'matched_remaining_power', 'amplitude_power', 'curvature_power')
SPECTRAL_MODES = ('direct', 'exact_noise', 'r31', 'learned', 'exact_near', 'exact_middle', 'exact_far',
                  'exact_without_near', 'exact_without_middle', 'exact_without_far', 'exact_shape')
SPECTRAL_METRICS = ('near_power', 'middle_power', 'far_power', 'exact_shape_power', 'learned_power')
BAND_SWAP_MODES = ('direct', 'exact_noise', 'r31', 'learned', 'r48', 'new_with_r48_middle', 'r48_with_new_middle',
                   'new_exact_middle_matched', 'new_exact_middle_full', 'exact_shape')
BAND_SWAP_METRICS = ('new_middle_power', 'r48_middle_power', 'exact_middle_power', 'r48_at_new_power',
                     'new_at_r48_power', 'exact_at_new_power', 'new_middle_cosine', 'r48_middle_cosine')
QUADRATURE_MODES = ('direct', 'exact_noise', 'r31', 'learned', 'matched_radial', 'matched_tangent',
                    'matched_quadratures', 'new_exact_middle_matched', 'new_exact_middle_full',
                    'full_radial', 'full_tangent', 'exact_shape')
QUADRATURE_CONTROLS = ('direct', 'exact_noise', 'r31', 'learned', 'new_exact_middle_matched',
                       'new_exact_middle_full', 'exact_shape')
QUADRATURE_METRICS = ('learned_radial_power', 'learned_tangent_power', 'exact_radial_power', 'exact_tangent_power',
                      'matched_radial_power', 'matched_tangent_power', 'learned_middle_power', 'exact_middle_power',
                      'radial_cosine', 'tangent_cosine')
PHASE_SPAN_MODES = ('direct', 'exact_noise', 'r31', 'learned', 'learned_middle_phase', 'matched_middle_phase',
                    'exact_middle_phase', 'exact_middle', 'exact_phase_complement', 'exact_full_phase',
                    'exact_full_amplitude', 'exact_shape')
PHASE_SPAN_CONTROLS = ('direct', 'exact_noise', 'r31', 'learned', 'exact_shape')
PHASE_SPAN_METRICS = ('learned_middle_phase_power', 'matched_middle_phase_power', 'exact_middle_phase_power',
                      'exact_middle_power', 'exact_phase_complement_power', 'exact_full_phase_power',
                      'exact_full_amplitude_power', 'exact_shape_power')
PHASE_EXCHANGE_MODES = ('direct', 'exact_noise', 'r31', 'learned', 'full_phase', 'keep_middle_swap_outer',
                        'keep_full_middle_swap_outer', 'matched_oracle_outer', 'exact_oracle_outer',
                        'exact_phase', 'exact_shape')
PHASE_EXCHANGE_METRICS = ('swapped_outer_power', 'matched_oracle_outer_power', 'exact_oracle_outer_power',
                          'outer_exchange_cosine', 'reverse_swap_power')
OUTER_SPLIT_MODES = ('direct', 'exact_noise', 'r55', 'learned', 'without_near', 'without_far', 'matched_near',
                     'matched_far', 'matched_both', 'exact_outer')
OUTER_SPLIT_METRICS = ('learned_near_power', 'learned_far_power', 'matched_near_power', 'matched_far_power',
                       'exact_near_power', 'exact_far_power', 'cross_band_remainder_power', 'learned_outer_power')
SPLIT_EXCHANGE_MODES = ('direct', 'exact_noise', 'r55', 'learned', 'older', 'new_near_matched', 'new_far_matched',
                        'new_both_matched', 'new_doses', 'new_full_bands', 'oracle_near_matched', 'oracle_both_matched')
SPLIT_EXCHANGE_METRICS = ('old_near_power', 'new_near_power', 'old_far_power', 'new_far_power',
                          'swapped_near_power', 'swapped_far_power',
                          'old_near_cosine', 'new_near_cosine', 'old_far_cosine', 'new_far_cosine',
                          'near_dose_blocked_fraction', 'far_dose_blocked_fraction')
OUTER_REDRAW_MODES = ('direct', 'exact_noise', 'r55', 'learned', 'matched_near', 'matched_both',
                     'bias_near_matched', 'bias_both_matched', 'innovation_near_matched', 'innovation_both_matched',
                     'full_bias', 'full_innovation')
OUTER_REDRAW_METRICS = ('exact_near_power', 'exact_far_power', 'bias_near_cross_power', 'bias_far_cross_power',
                       'innovation_near_power', 'innovation_far_power', 'learned_near_power', 'learned_far_power',
                       'bias_matched_near_power', 'bias_matched_far_power',
                       'innovation_matched_near_power', 'innovation_matched_far_power')


def split_direction(edit, exact_edit):
    """Real projection onto the feasible oracle direction within each chirp."""
    observed = edit.unflatten(-1, (-1, CHIRP_POINTS))
    reference = exact_edit.reshape_as(observed)
    energy = reference.abs().square().sum(-1, keepdim=True)
    coefficient = (observed * reference.conj()).real.sum(-1, keepdim=True) / energy.clamp_min(1e-12)
    aligned = (coefficient * reference).flatten(-2)
    return aligned, edit - aligned


def readouts(head, dura, threshold, raw, exact):
    scale, y, *_, predicted = observation_context(dura, raw)
    removed, log_variance = head.parent_terms(y, predicted)
    parent = y - removed
    learned = y - (removed + head.removed_delta(y, predicted, removed, log_variance))
    edit = parent - learned
    oracle = chirp_shape(parent - exact / scale, parent)
    aligned, transverse = split_direction(edit, oracle)
    active = offband_power(y) > threshold
    proposals = (parent, learned, parent - .5 * edit, parent - aligned,
                 parent - transverse, parent - .5 * oracle, parent - oracle)
    inputs = (raw, exact, *(keep_low_noise(raw, p * scale, active) for p in proposals))
    reference = exact / scale
    metrics = (edit, aligned, transverse, oracle,
               proposals[1] - reference, proposals[3] - reference, proposals[2] - reference)
    normalized = torch.stack([x.abs().square().mean(-1) for x in metrics], dim=-1)
    return inputs, normalized


def match_edit_norm(oracle, learned):
    norm = torch.linalg.vector_norm(oracle, dim=-1, keepdim=True)
    amount = torch.linalg.vector_norm(learned, dim=-1, keepdim=True)
    return torch.where(norm > 1e-12, oracle * (amount / norm.clamp_min(1e-12)), learned)


def factorized_readouts(head, backbone, dura, threshold, raw, exact):
    scale, y, *_, predicted = observation_context(dura, raw)
    removed, variance = head.parent_terms(y, predicted)
    inputs = y, predicted, removed, variance
    common, private, parent, axis = head.proposals(*inputs)
    split = partial(coherent_chirp_edit, reference=parent, axis=axis)
    old = backbone.removed_delta(*inputs)
    old_common = split(old)
    old_private = old - old_common
    main = private + split(common - private)
    new_common = split(common)
    new_private = private - split(private)
    target = chirp_shape(parent - exact / scale, parent)
    target_common = split(target)
    target_private = target - target_common
    matched_common = match_edit_norm(target_common, new_common)
    matched_private = match_edit_norm(target_private, new_private)
    edits = (old, main, new_common + old_private, old_common + new_private,
             matched_common + new_private, new_common + matched_private, target)
    active = offband_power(y) > threshold
    results = (raw, exact, *(keep_low_noise(raw, (y - (removed + edit)) * scale, active) for edit in edits))
    energy = (new_common, new_private, target_common, target_private, matched_common, matched_private)
    return results, torch.stack([x.abs().square().mean(-1) for x in energy], dim=-1)


def response_terms(head, dura, raw, exact):
    scale, observed, *_, predicted = observation_context(dura, raw)
    removed, variance = head.parent_terms(observed, predicted)
    reference = exact / scale
    baseline = observed - removed
    error = baseline - reference
    geometry = private_chirp_geometry(baseline)
    shape = chirp_shape(error, baseline)
    learned = head.removed_delta(observed, predicted, removed, variance, geometry=geometry)
    return scale, observed, removed, learned, shape, geometry, error


def private_readouts(head, dura, threshold, raw, exact):
    scale, observed, removed, learned, shape, geometry, error = response_terms(head, dura, raw, exact)
    private = private_chirp_edit(error, *geometry)
    complement = shape - private
    matched = match_edit_norm(private, learned)
    edits = (torch.zeros_like(learned), learned, matched, .5 * private, private, complement, shape)
    active = offband_power(observed) > threshold
    results = (raw, exact, *(keep_low_noise(raw, (observed - (removed + edit)) * scale, active) for edit in edits))
    energy = (learned, matched, private, complement, shape, error - private)
    return results, torch.stack([x.abs().square().mean(-1) for x in energy], dim=-1)


def joint_dose_edits(learned, shape, geometry):
    original_private = private_chirp_edit(learned, *geometry)
    exact_private = private_chirp_edit(shape, *geometry)
    original_complement = learned - original_private
    exact_complement = shape - exact_private
    directions = match_edit_norm(exact_private, original_private) + match_edit_norm(exact_complement, original_complement)
    private_norm = torch.linalg.vector_norm(exact_private, dim=-1, keepdim=True)
    complement_norm = torch.linalg.vector_norm(exact_complement, dim=-1, keepdim=True)
    original_private_norm = torch.linalg.vector_norm(original_private, dim=-1, keepdim=True)
    original_complement_norm = torch.linalg.vector_norm(original_complement, dim=-1, keepdim=True)
    allocation = (original_private * (private_norm / original_private_norm.clamp_min(1e-12))
                  + original_complement * (complement_norm / original_complement_norm.clamp_min(1e-12)))
    return (match_edit_norm(directions, learned), match_edit_norm(allocation, learned),
            match_edit_norm(shape, learned), original_private, exact_private)


def joint_readouts(head, dura, threshold, raw, exact):
    scale, observed, removed, learned, shape, geometry, _ = response_terms(head, dura, raw, exact)
    directions, allocation, joint, learned_private, exact_private = joint_dose_edits(learned, shape, geometry)
    edits = (torch.zeros_like(learned), learned, directions, allocation, joint, .5 * shape, shape)
    active = offband_power(observed) > threshold
    results = (raw, exact, *(keep_low_noise(raw, (observed - (removed + edit)) * scale, active) for edit in edits))
    energy = (learned, directions, allocation, joint, shape, learned_private, exact_private)
    return results, torch.stack([x.abs().square().mean(-1) for x in energy], dim=-1)


def balanced_readouts(head, backbone, dura, threshold, raw, exact):
    scale, observed, *_, predicted = observation_context(dura, raw)
    removed, variance = head.parent_terms(observed, predicted)
    baseline = observed - removed
    geometry = private_chirp_geometry(baseline)
    args = observed, predicted, removed, variance
    private, complement, fraction, gain, level = head.directions_and_dose(*args, geometry=geometry)
    direction = mixed_shape_direction(private, complement, fraction)
    learned = direction * gain.clamp(0, 2) * level
    earlier = backbone.removed_delta(*args, geometry=geometry)
    shape = chirp_shape(baseline - exact / scale, baseline)
    learned_with_earlier = match_edit_norm(direction, earlier)
    exact_with_learned = match_edit_norm(shape, learned)
    exact_with_earlier = match_edit_norm(shape, earlier)
    edits = (torch.zeros_like(learned), learned, earlier, learned_with_earlier, exact_with_learned,
             exact_with_earlier, shape)
    active = offband_power(observed) > threshold
    results = (raw, exact, *(keep_low_noise(raw, (observed - (removed + edit)) * scale, active) for edit in edits))
    powers = [x.abs().square().mean(-1) for x in edits[1:]]
    target_norm = torch.linalg.vector_norm(shape, dim=-1)
    cosine = [(x.conj() * shape).real.sum(-1) / (torch.linalg.vector_norm(x, dim=-1) * target_norm).clamp_min(1e-12)
              for x in (direction, earlier)]
    return results, torch.stack((*powers, *cosine), dim=-1)


@torch.no_grad()
def signature_span(frontend, baseline, shape):
    target = packet_signature(frontend, baseline - shape).unflatten(-1, (-1, 6))
    with torch.enable_grad():
        probe = baseline.detach().requires_grad_(True)
        error = packet_signature(frontend, probe).reshape_as(target) - target
        amplitude = torch.autograd.grad(error[..., :2].square().sum(), probe, retain_graph=True)[0]
        curvature = torch.autograd.grad(error[..., 2:].square().sum(), probe)[0]
    amplitude = chirp_shape(amplitude, baseline)
    curvature = chirp_shape(curvature, baseline)
    _, curvature = split_direction(curvature, amplitude)
    amplitude, _ = split_direction(shape, amplitude)
    curvature, _ = split_direction(shape, curvature)
    return amplitude, curvature


def packet_signature_readouts(head, frontend, dura, threshold, raw, exact):
    scale, observed, removed, learned, shape, _, _ = response_terms(head, dura, raw, exact)
    amplitude, curvature = signature_span(frontend, observed - removed, shape)
    feature = amplitude + curvature
    remaining = shape - feature
    matched_feature = match_edit_norm(feature, learned)
    matched_remaining = match_edit_norm(remaining, learned)
    edits = (torch.zeros_like(learned), learned, feature, remaining, matched_feature, matched_remaining, shape)
    active = offband_power(observed) > threshold
    results = (raw, exact, *(keep_low_noise(raw, (observed - (removed + edit)) * scale, active) for edit in edits))
    energy = (learned, feature, remaining, shape, matched_feature, matched_remaining, amplitude, curvature)
    return results, torch.stack([x.abs().square().mean(-1) for x in energy], dim=-1)


def dechirped_shape_bands(shape, baseline, chirp):
    spectrum, masks = carrier_band_coordinates(shape, baseline, chirp)
    bands = tuple(spectrum * mask for mask in masks)
    parts = tuple(gain_free_band(x, baseline, chirp) for x in bands)
    power = [x.abs().square().mean((-2, -1)) for x in bands]
    return parts, torch.stack((*power, spectrum.abs().square().mean((-2, -1))), dim=-1)


def spectral_readouts(head, dura, threshold, raw, exact):
    scale, observed, removed, learned, shape, _, _ = response_terms(head, dura, raw, exact)
    bands, power = dechirped_shape_bands(shape, observed - removed, head.chirp)
    complements = tuple(shape - band for band in bands)
    edits = (torch.zeros_like(learned), learned, *bands, *complements, shape)
    active = offband_power(observed) > threshold
    results = (raw, exact, *(keep_low_noise(raw, (observed - (removed + edit)) * scale, active) for edit in edits))
    return results, torch.cat((power, learned.abs().square().mean(-1, keepdim=True)), dim=-1)


def middle_band_swaps(learned, earlier, shape, baseline, chirp):
    middle, earlier_middle, exact_middle = (dechirped_shape_bands(x, baseline, chirp)[0][1]
                                            for x in (learned, earlier, shape))
    donor_earlier = match_edit_norm(earlier_middle, middle)
    donor_new = match_edit_norm(middle, earlier_middle)
    donor_exact = match_edit_norm(exact_middle, middle)
    others = learned - middle
    outputs = (others + donor_earlier, earlier - earlier_middle + donor_new,
               others + donor_exact, others + exact_middle)
    powers = [x.abs().square().mean(-1) for x in (middle, earlier_middle, exact_middle,
                                                donor_earlier, donor_new, donor_exact)]
    cosine = [(x.conj() * exact_middle).real.mean(-1) / (x.abs().square().mean(-1).sqrt() * powers[2].sqrt()).clamp_min(1e-12)
              for x in (middle, earlier_middle)]
    return outputs, torch.stack((*powers, *cosine), dim=-1)


def band_swap_readouts(head, backbone, dura, threshold, raw, exact):
    scale, observed, *_, predicted = observation_context(dura, raw)
    removed, variance = head.parent_terms(observed, predicted)
    baseline = observed - removed
    geometry = private_chirp_geometry(baseline)
    args = observed, predicted, removed, variance
    learned, earlier = (x.removed_delta(*args, geometry=geometry) for x in (head, backbone))
    shape = chirp_shape(baseline - exact / scale, baseline)
    swapped, metric = middle_band_swaps(learned, earlier, shape, baseline, head.chirp)
    edits = (torch.zeros_like(learned), learned, earlier, *swapped, shape)
    active = offband_power(observed) > threshold
    results = (raw, exact, *(keep_low_noise(raw, (observed - (removed + edit)) * scale, active) for edit in edits))
    return results, metric


def middle_quadrature_edits(learned, shape, baseline, chirp):
    middle, exact_middle = (dechirped_shape_bands(x, baseline, chirp)[0][1] for x in (learned, shape))
    radial, tangent = split_local_quadrature(middle, baseline)
    exact_radial, exact_tangent = split_local_quadrature(exact_middle, baseline)
    matched_radial = match_edit_norm(exact_radial, radial)
    matched_tangent = match_edit_norm(exact_tangent, tangent)
    others = learned - middle
    edits = (others + (matched_radial + tangent), others + (radial + matched_tangent),
             others + (matched_radial + matched_tangent), others + match_edit_norm(exact_middle, middle),
             others + exact_middle, others + (exact_radial + tangent), others + (radial + exact_tangent))
    components = radial, tangent, exact_radial, exact_tangent, matched_radial, matched_tangent, middle, exact_middle
    powers = [x.abs().square().mean(-1) for x in components]
    cosines = [(guess.conj() * truth).real.mean(-1) / norm.clamp_min(1e-12)
               for guess, truth, norm in ((radial, exact_radial, powers[0].sqrt() * powers[2].sqrt()),
                                          (tangent, exact_tangent, powers[1].sqrt() * powers[3].sqrt()))]
    return edits, torch.stack((*powers, *cosines), dim=-1)


def middle_quadrature_readouts(head, dura, threshold, raw, exact):
    scale, observed, removed, learned, shape, _, _ = response_terms(head, dura, raw, exact)
    alternatives, metrics = middle_quadrature_edits(learned, shape, observed - removed, head.chirp)
    edits = (torch.zeros_like(learned), learned, *alternatives, shape)
    active = offband_power(observed) > threshold
    results = (raw, exact, *(keep_low_noise(raw, (observed - (removed + edit)) * scale, active) for edit in edits))
    return results, metrics


def phase_span_edits(learned, shape, baseline, chirp):
    learned_phase = middle_phase_edit(learned, baseline, chirp)
    spectrum, (_, middle, _) = carrier_band_coordinates(shape, baseline, chirp)
    exact_middle = gain_free_band(spectrum * middle, baseline, chirp)
    _, medium_phase = split_local_quadrature(exact_middle, baseline)
    full_amplitude, full_phase = split_local_quadrature(shape, baseline)
    matched_phase = match_edit_norm(medium_phase, learned_phase)
    edits = (learned_phase, matched_phase, medium_phase, exact_middle,
             full_phase - medium_phase, full_phase, full_amplitude)
    powers = torch.stack([x.abs().square().mean(-1) for x in (*edits, shape)], dim=-1)
    return edits, powers


def phase_span_readouts(head, dura, threshold, raw, exact):
    scale, observed, removed, learned, shape, _, _ = response_terms(head, dura, raw, exact)
    alternatives, metrics = phase_span_edits(learned, shape, observed - removed, head.chirp)
    edits = (torch.zeros_like(learned), learned, *alternatives, shape)
    active = offband_power(observed) > threshold
    results = (raw, exact, *(keep_low_noise(raw, (observed - (removed + edit)) * scale, active) for edit in edits))
    return results, metrics


def phase_exchange_readouts(head, full_head, dura, threshold, raw, exact):
    scale, observed, *_, predicted = observation_context(dura, raw)
    removed, variance = head.parent_terms(observed, predicted)
    baseline = observed - removed
    geometry = private_chirp_geometry(baseline)
    inputs = observed, predicted, removed, variance
    middle, full = (model.removed_delta(*inputs, geometry=geometry) for model in (head, full_head))
    staged = observed - (removed + middle)
    full_baseline = observed - (removed + full)
    swap = protected_outer_edit(full - middle, staged, head.chirp)
    reverse_swap = protected_outer_edit(middle - full, full_baseline, head.chirp)
    target = chirp_shape(staged - exact / scale, staged)
    oracle_outer = protected_outer_phase(target, staged, head.chirp)
    matched = match_edit_norm(oracle_outer, swap)
    oracle = chirp_shape(baseline - exact / scale, baseline)
    _, oracle_phase = split_local_quadrature(oracle, baseline)
    edits = (torch.zeros_like(middle), middle, full, middle + swap, full + reverse_swap, middle + matched,
             middle + oracle_outer, oracle_phase, oracle)
    active = offband_power(observed) > threshold
    outputs = (raw, exact, *(keep_low_noise(raw, (observed - (removed + edit)) * scale, active) for edit in edits))
    powers = [x.abs().square().mean(-1) for x in (swap, matched, oracle_outer)]
    cosine = (swap.conj() * oracle_outer).real.mean(-1)
    cosine = cosine / (powers[0].sqrt() * powers[2].sqrt()).clamp_min(1e-12)
    return outputs, torch.stack((*powers, cosine.clamp(-1, 1), reverse_swap.abs().square().mean(-1)), dim=-1)


def outer_split_readouts(head, dura, threshold, raw, exact):
    scale, observed, removed, learned, target, _, _ = response_terms(head, dura, raw, exact)
    baseline = observed - removed
    near, far, remainder = protected_outer_split(learned, baseline, head.chirp)
    oracle = protected_outer_phase(target, baseline, head.chirp)
    oracle_near, oracle_far, _ = protected_outer_split(oracle, baseline, head.chirp)
    matched_near, matched_far = (match_edit_norm(new, old) for new, old in ((oracle_near, near), (oracle_far, far)))
    edits = (torch.zeros_like(learned), learned, learned - near, learned - far,
             learned - near + matched_near, learned - far + matched_far, (matched_near + matched_far) + remainder,
             oracle)
    active = offband_power(observed) > threshold
    outputs = (raw, exact, *(keep_low_noise(raw, (observed - (removed + edit)) * scale, active) for edit in edits))
    powers = (near, far, matched_near, matched_far, oracle_near, oracle_far, remainder, learned)
    return outputs, torch.stack([x.abs().square().mean(-1) for x in powers], dim=-1)


def split_outer_exchange_edits(old, new, oracle, baseline, chirp):
    old_near, old_far, remainder = protected_outer_split(old, baseline, chirp)
    new_near, new_far, _ = protected_outer_split(new, baseline, chirp)
    exact_near, exact_far, _ = protected_outer_split(oracle, baseline, chirp)
    near_at_old = match_edit_norm(new_near, old_near)
    far_at_old = match_edit_norm(new_far, old_far)
    near_true = match_edit_norm(exact_near, old_near)
    far_true = match_edit_norm(exact_far, old_far)
    dose_edits, blocked_doses = [], []
    for original, donor in ((old_near, new_near), (old_far, new_far)):
        no_direction = torch.linalg.vector_norm(original, dim=-1, keepdim=True) <= 1e-12
        donor_present = torch.linalg.vector_norm(donor, dim=-1, keepdim=True) > 1e-12
        dose_edits.append(torch.where(no_direction, original, match_edit_norm(original, donor)))
        blocked_doses.append((no_direction & donor_present).squeeze(-1))
    edits = (
        old - old_near + near_at_old,
        old - old_far + far_at_old,
        (near_at_old + far_at_old) + remainder,
        (dose_edits[0] + dose_edits[1]) + remainder,
        (new_near + new_far) + remainder,
        old - old_near + near_true,
        (near_true + far_true) + remainder,
    )
    directions = (old_near, new_near, old_far, new_far)
    powers = [x.abs().square().mean(-1) for x in (*directions, near_at_old, far_at_old)]
    cosines = []
    for index, (x, y) in enumerate(zip(directions, (exact_near, exact_near, exact_far, exact_far), strict=True)):
        scale = powers[index].sqrt() * y.abs().square().mean(-1).sqrt()
        cosines.append(((x.conj() * y).real.mean(-1) / scale.clamp_min(1e-12)).clamp(-1, 1))
    return edits, torch.stack((*powers, *cosines, *blocked_doses), dim=-1)


def split_outer_exchange_readouts(head, old_head, dura, threshold, raw, exact):
    scale, observed, *_, predicted = observation_context(dura, raw)
    removed, variance = head.parent_terms(observed, predicted)
    baseline = observed - removed
    geometry = private_chirp_geometry(baseline)
    args = observed, predicted, removed, variance
    new, old = (model.removed_delta(*args, geometry=geometry) for model in (head, old_head))
    oracle = protected_outer_phase(chirp_shape(baseline - exact / scale, baseline), baseline, head.chirp)
    alternatives, metrics = split_outer_exchange_edits(old, new, oracle, baseline, head.chirp)
    edits = (torch.zeros_like(old), new, old, *alternatives)
    active = offband_power(observed) > threshold
    outputs = (raw, exact, *(keep_low_noise(raw, (observed - (removed + edit)) * scale, active) for edit in edits))
    return outputs, metrics


def outer_redraw_edits(learned, primary_error, half_errors, baseline, chirp):
    """Project independent half-mean errors in the same primary R55 frame."""
    def project(error):
        return protected_outer_phase(chirp_shape(error, baseline), baseline, chirp)

    exact = project(primary_error)
    first, second = (project(error) for error in half_errors)
    bias = (first + second) * .5
    innovation = exact - bias
    old_near, old_far, remainder = protected_outer_split(learned, baseline, chirp)
    exact_near, exact_far, _ = protected_outer_split(exact, baseline, chirp)
    bias_near, bias_far, _ = protected_outer_split(bias, baseline, chirp)
    innovation_near, innovation_far, _ = protected_outer_split(innovation, baseline, chirp)

    def matched(near, far, *, retain_if_zero=False):
        def replace(donor, original):
            result = match_edit_norm(donor, original)
            if retain_if_zero:
                has_direction = torch.linalg.vector_norm(donor, dim=-1, keepdim=True) > 1e-12
                result = torch.where(has_direction, result, original)
            return result

        near, far = replace(near, old_near), replace(far, old_far)
        if retain_if_zero:
            first = learned + (near - old_near)
            return (first, first + (far - old_far)), (near, far)
        return (learned - old_near + near, (near + far) + remainder), (near, far)

    exact_edits, _ = matched(exact_near, exact_far)
    bias_edits, bias_matched = matched(bias_near, bias_far, retain_if_zero=True)
    innovation_edits, innovation_matched = matched(innovation_near, innovation_far, retain_if_zero=True)
    first_parts = protected_outer_split(first, baseline, chirp)[:2]
    second_parts = protected_outer_split(second, baseline, chirp)[:2]
    cross_power = [(x.conj() * y).real.mean(-1) for x, y in zip(first_parts, second_parts, strict=True)]

    def powers(*values):
        return [x.abs().square().mean(-1) for x in values]

    moments = (*powers(exact_near, exact_far), *cross_power, *powers(innovation_near, innovation_far, old_near, old_far),
               *powers(*bias_matched, *innovation_matched))
    return (*exact_edits, *bias_edits, *innovation_edits, bias, innovation), torch.stack(moments, dim=-1)


def outer_redraw_readouts(head, dura, threshold, raw, exact, *redrawn):
    scale, observed, removed, learned, _, _, primary_error = response_terms(head, dura, raw, exact)
    baseline = observed - removed

    def r55_estimate(waveform):
        draw_scale, draw, *_, predicted = observation_context(dura, waveform)
        removal, _ = head.parent_terms(draw, predicted)
        return keep_low_noise(waveform, (draw - removal) * draw_scale, offband_power(draw) > threshold)

    estimates = torch.stack([r55_estimate(waveform) for waveform in redrawn])
    # A deterministic replay has no innovation. Use the identical primary
    # error rather than subtracting in two different floating-point frames.
    unchanged = (torch.stack(redrawn) == raw).all(dim=-1).all(dim=0)[:, None]
    half_errors = tuple(torch.where(unchanged, primary_error, (group.mean(0) - exact) / scale)
                        for group in estimates.chunk(2))
    alternatives, metrics = outer_redraw_edits(learned, primary_error, half_errors, baseline, head.chirp)
    edits = (torch.zeros_like(learned), learned, *alternatives)
    active = offband_power(observed) > threshold
    outputs = (raw, exact, *(keep_low_noise(raw, (observed - (removed + edit)) * scale, active) for edit in edits))
    return outputs, torch.cat((metrics, active[:, None]), dim=-1)


def audit_modes(rt):
    if rt.get('outer_redraw', False):
        return OUTER_REDRAW_MODES, OUTER_REDRAW_METRICS
    if rt.get('split_exchange', False):
        return SPLIT_EXCHANGE_MODES, SPLIT_EXCHANGE_METRICS
    if rt.get('outer_split', False):
        return OUTER_SPLIT_MODES, OUTER_SPLIT_METRICS
    if rt.get('phase_exchange', False):
        return PHASE_EXCHANGE_MODES, PHASE_EXCHANGE_METRICS
    if rt.get('phase_span', False):
        return PHASE_SPAN_MODES, PHASE_SPAN_METRICS
    if rt.get('middle_quadrature', False):
        return QUADRATURE_MODES, QUADRATURE_METRICS
    if rt.get('band_supervision', False):
        return BAND_SWAP_MODES, BAND_SWAP_METRICS
    if rt.get('spectral_directions', False):
        return SPECTRAL_MODES, SPECTRAL_METRICS
    if rt.get('packet_geometry', False):
        return PACKET_MODES, PACKET_METRICS
    if rt.get('balanced_directions', False):
        return BALANCED_MODES, BALANCED_METRICS
    if rt.get('joint_shape_geometry', False):
        return JOINT_MODES, JOINT_METRICS
    if rt.get('private_response', False):
        return PRIVATE_MODES, PRIVATE_METRICS
    if rt.get('factorized_shape', False):
        return FACTORIZED_MODES, FACTORIZED_METRICS
    return MODES, METRICS


@torch.no_grad()
def predict(rt):
    activate(rt)
    root, source = (Path(rt[k]) for k in ('run_root', 'source_root'))
    head, dura, reader, threshold, contract = frozen(rt)
    factorized = rt.get('factorized_shape', False)
    packet = rt.get('packet_geometry', False)
    spectral = rt.get('spectral_directions', False)
    band_swap = rt.get('band_supervision', False)
    quadrature = rt.get('middle_quadrature', False)
    phase_span = rt.get('phase_span', False)
    phase_exchange = rt.get('phase_exchange', False)
    outer_split = rt.get('outer_split', False)
    outer_redraw = rt.get('outer_redraw', False)
    split_exchange = rt.get('split_exchange', False)
    balanced = rt.get('balanced_directions', False) and not (packet or spectral)
    modes, metric_names = audit_modes(rt)
    if outer_redraw:
        render = partial(outer_redraw_readouts, head)
    elif split_exchange:
        old_head, _ = outer_phase_backbone(rt, contract)
        render = partial(split_outer_exchange_readouts, head, old_head)
    elif outer_split:
        render = partial(outer_split_readouts, head)
    elif phase_exchange:
        full_head, _ = phase_backbone(rt, contract, full_band=True)
        render = partial(phase_exchange_readouts, head, full_head)
    elif phase_span:
        render = partial(phase_span_readouts, head)
    elif quadrature:
        render = partial(middle_quadrature_readouts, head)
    elif band_swap:
        backbone, _ = spectral_backbone(rt, contract)
        render = partial(band_swap_readouts, head, backbone)
    elif spectral:
        render = partial(spectral_readouts, head)
    elif packet:
        frontend, _ = source_tools(rt, next(head.parameters()).device)
        frontend.requires_grad_(False)
        render = partial(packet_signature_readouts, head, frontend)
    elif factorized:
        backbone, _ = direction_backbone(rt, contract)
        render = partial(factorized_readouts, head, backbone)
    elif balanced:
        backbone, _ = joint_shape_backbone(rt, contract)
        render = partial(balanced_readouts, head, backbone)
    elif rt.get('joint_shape_geometry', False):
        render = partial(joint_readouts, head)
    else:
        render = partial(private_readouts if rt.get('private_response', False) else readouts, head)

    def evaluate(batch):
        waves = (as_iq(np.stack(x)) for x in zip(*batch, strict=True))
        outputs, metrics = render(dura, threshold, *waves)
        if not torch.isfinite(metrics).all():
            raise ValueError('Nonfinite source shape direction metrics')
        return np.stack([class_ids(reader, waveform) for waveform in outputs]), metrics.tolist()

    raw = native(source, 'U_s', contract['counts']['U_s'])[0]
    smoke_row = (0, SOURCE[0], raw)
    source_views = partial(components, WAVEFORM_NAMESPACE)
    smoke = source_views(SCENES[-1], smoke_row)
    if outer_redraw:
        legacy = smoke
        bind_redraw_simulator(rt['release_root'])
        source_views = bias_observations
        smoke = source_views(SCENES[-1], smoke_row)
        if (len(smoke) != BIAS_DRAWS + 2 or not all(
                np.array_equal(a, b) for a, b in zip(legacy, smoke[:2], strict=True))
                or any(np.array_equal(smoke[0], draw) for draw in smoke[2:])
                or np.array_equal(smoke[2], smoke[-1])):
            raise ValueError('Source redraws must preserve the primary and exact replay with independent noise')
    guesses, _ = evaluate([smoke])
    if guesses.shape != (len(modes), 1):
        raise ValueError('Real source-only shape direction smoke returned the wrong modes')
    write(root / 'smoke.json', dict(status='PASS', source_role='U_s', target_reads=0))
    print('OBSERVATION_SHAPE_DIRECTION_SMOKE PASS', flush=True)

    rows, rx, ids = panel(source, contract)
    parent_root = (rt['wiener_middle_phase_fit_root'] if outer_split or split_exchange else
                   rt['wiener_exact_peer_fit_root'] if factorized else rt['wiener_shape_fit_root'])
    archives = [(Path(parent_root), ('chirp_noise_only',)), (Path(rt['fit_root']), ('direct', 'exact_noise', 'chirp_noise_only'))]
    if balanced:
        archives.append((Path(rt['wiener_joint_shape_fit_root']), ('chirp_noise_only',)))
    if band_swap and not (quadrature or phase_span):
        archives.append((Path(rt['wiener_spectral_fit_root']), ('chirp_noise_only',)))
    if phase_exchange:
        archives.append((Path(rt['wiener_full_phase_fit_root']), ('chirp_noise_only',)))
    if split_exchange:
        archives.append((Path(rt['wiener_outer_phase_fit_root']), ('chirp_noise_only',)))
    expected_rows = []
    for path, expected_modes in archives:
        stamp = read(path / 'source-predictions.json')
        if (stamp['status'], stamp['physical_ids'], stamp['views'], stamp['source_truth_reads'], stamp['target_reads']) != (
            'PREDICTIONS_FROZEN', ids, list(VIEWS), 0, 0
        ):
            raise ValueError('Expected both frozen, same-row source controls')
        indices = [stamp['modes'].index(mode) for mode in expected_modes]
        with np.load(path / 'predictions.npz', allow_pickle=False) as archive:
            expected_rows.append({scene: archive[scene][indices] for scene in SCENES})
    parent, new, *extra = expected_rows
    if quadrature or phase_span or split_exchange or outer_redraw:
        source_controls = None
        if outer_redraw:
            prior = Path(rt['outer_split_audit_root'])
            controls = modes[:6]
        elif split_exchange:
            prior = Path(rt['outer_split_audit_root'])
            controls = ('direct', 'exact_noise', 'r55', 'older', 'oracle_near_matched', 'oracle_both_matched')
            source_controls = ('direct', 'exact_noise', 'r55', 'learned', 'matched_near', 'matched_both')
        else:
            prior = Path(rt['quadrature_audit_root' if phase_span else 'band_swap_audit_root'])
            controls = PHASE_SPAN_CONTROLS if phase_span else QUADRATURE_CONTROLS
        stamp = read(prior / 'source-predictions.json')
        if (stamp['status'], stamp['physical_ids'], stamp['views'], stamp['source_truth_reads'], stamp['target_reads']) != (
                'PREDICTIONS_FROZEN', ids, list(SCENES), 0, 0):
            raise ValueError('Expected same-row source middle-band swap controls')
        indices = [stamp['modes'].index(name) for name in (source_controls or controls)]
        with np.load(prior / 'predictions.npz', allow_pickle=False) as archive:
            historical_controls = {scene: archive[scene][indices] for scene in SCENES}
        historical_indices = [modes.index(name) for name in controls]
    data = native(source, 'V', contract['counts']['V'])
    jobs = [(int(i), SOURCE[int(r)], data[i]) for i, r in zip(rows, rx, strict=True)]
    predictions, waveform, active_counts = {}, {}, {}
    with ThreadPoolExecutor(max_workers=6) as pool:
        for scene in SCENES:
            stream = pool.map(partial(source_views, scene), jobs)
            chunks, powers = [], []
            for start in range(0, len(jobs), BATCH):
                batch = [next(stream) for _ in range(min(BATCH, len(jobs) - start))]
                guesses, energy = evaluate(batch)
                chunks.append(guesses)
                powers.extend(energy)
            values = np.concatenate(chunks, axis=1)
            controls = np.concatenate((new[scene][:2], parent[scene], new[scene][2:], *(x[scene] for x in extra)))
            if not np.array_equal(values[:len(controls)], controls):
                raise ValueError(f'Shape direction diagnostics failed to reproduce the registered source baseline at {scene}')
            if ((quadrature or phase_span or split_exchange or outer_redraw)
                    and not np.array_equal(values[historical_indices], historical_controls[scene])):
                raise ValueError(f'Phase diagnostics failed to reproduce earlier frozen controls at {scene}')
            predictions[scene] = values
            moments = np.asarray(powers)
            if outer_redraw:
                # Only active primary rows receive the projected correction.
                active = moments[:, -1].astype(bool)
                active_counts[scene] = int(active.sum())
                waveform[scene] = moments[active, :-1].mean(0).tolist() if active.any() else None
            else:
                waveform[scene] = moments.mean(0).tolist()
            print('OBSERVATION_SHAPE_DIRECTION_PREDICTED', scene, len(jobs), flush=True)
    np.savez(root / 'predictions.npz', **predictions)
    redraw_count = {'draws': BIAS_DRAWS, 'active_counts': active_counts} if outer_redraw else {}
    write(root / 'waveform.json', dict(metrics=list(metric_names), by_scene=waveform, target_reads=0, **redraw_count))
    write(root / 'source-predictions.json', dict(status='PREDICTIONS_FROZEN', physical_ids=ids,
          modes=list(modes), views=list(SCENES), source_truth_reads=0, target_reads=0))


def main():
    from .publish import release, release_commit

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('publish', 'dispatch', 'predict-audit', 'score-audit'))
    parser.add_argument('runtime', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--ssh-config', type=Path)
    audit = parser.add_mutually_exclusive_group()
    audit.add_argument('--factorized-interventions', action='store_true')
    audit.add_argument('--private-ceiling', action='store_true')
    audit.add_argument('--joint-dose', action='store_true')
    audit.add_argument('--balanced-dose', action='store_true')
    audit.add_argument('--packet-span', action='store_true')
    audit.add_argument('--spectral-bands', action='store_true')
    audit.add_argument('--middle-band-swap', action='store_true')
    audit.add_argument('--middle-quadrature', action='store_true')
    audit.add_argument('--phase-span', action='store_true')
    audit.add_argument('--phase-exchange', action='store_true')
    audit.add_argument('--outer-split', action='store_true')
    audit.add_argument('--split-exchange', action='store_true')
    audit.add_argument('--outer-redraw', action='store_true')
    args = parser.parse_args()
    rt = read(args.runtime)
    if args.phase == 'publish':
        rt = {key: rt[key] for key in ('project', 'python', 'frozen_sources')}
        project = PurePosixPath(rt['project'])
        runs, releases = project / 'runs', project / 'releases'
        factorized = args.factorized_interventions
        private = args.private_ceiling
        joint = args.joint_dose
        packet = args.packet_span
        quadrature = args.middle_quadrature
        phase_span = args.phase_span
        phase_exchange = args.phase_exchange
        outer_redraw = args.outer_redraw
        outer_split = args.outer_split or outer_redraw
        split_exchange = args.split_exchange
        band_swap = args.middle_band_swap or quadrature or phase_span
        spectral = args.spectral_bands or band_swap or phase_exchange or outer_split or split_exchange
        balanced = args.balanced_dose or packet or spectral
        run = (OUTER_REDRAW_RUN if outer_redraw else SPLIT_EXCHANGE_RUN if split_exchange else OUTER_SPLIT_RUN if outer_split
               else PHASE_EXCHANGE_RUN if phase_exchange else PHASE_SPAN_RUN if phase_span
               else MIDDLE_QUADRATURE_RUN if quadrature else BAND_SWAP_RUN if band_swap
               else SPECTRAL_AUDIT_RUN if spectral
               else PACKET_AUDIT_RUN if packet else BALANCED_AUDIT_RUN if balanced
               else JOINT_AUDIT_RUN if joint else PRIVATE_AUDIT_RUN if private else FACTORIZED_AUDIT_RUN if factorized else RUN)
        fit_run = (WIENER_SPLIT_OUTER_PHASE_RUN if split_exchange else WIENER_OUTER_PHASE_RUN if outer_split
                   else WIENER_MIDDLE_PHASE_RUN if phase_exchange
                   else WIENER_BAND_SUPERVISION_RUN if band_swap
                   else WIENER_SPECTRAL_DIRECTION_RUN if spectral
                   else WIENER_PACKET_GEOMETRY_RUN if packet else WIENER_BALANCED_RUN if balanced
                   else WIENER_JOINT_SHAPE_RUN if joint else WIENER_PRIVATE_RESPONSE_RUN if private
                   else WIENER_FACTORIZED_RUN if factorized else WIENER_EXACT_PEER_RUN)
        paired_response = private or joint or balanced
        rt.update(run_id=run, runner=__spec__.name, code_commit=release_commit(Path.cwd()),
                  run_root=str(runs / run), release_root=str(releases / f'{run}-release'),
                  source_root=str(releases / f'{DATA_RUN}-release' / 'data' / 'source'),
                  classifier_root=str(runs / AUG_RUN), dura_parent=str(runs / DURA_RUN),
                  w24_release_root=str(releases / f'{W24_RUN}-release'),
                  fit_root=str(runs / fit_run), wiener_shape_fit_root=str(runs / WIENER_SHAPE_RUN),
                  wiener_debias_fit_root=str(runs / WIENER_DEBIAS_RUN), wiener_complex_fit_root=str(runs / WIENER_COMPLEX_RUN),
                  wiener_phase_fit_root=str(runs / WIENER_PHASE_RUN), wiener_fit_root=str(runs / PEER_WIENER_RUN),
                  wiener_exact_shape=True, exact_peer=not paired_response, paired_identity=True, peer_reference=True,
                  expanded_peer=True, center_phase=True, factorized_shape=factorized, private_response=private,
                  joint_shape_geometry=joint, balanced_directions=balanced, packet_geometry=packet, noise_redraw=paired_response,
                  spectral_directions=spectral, band_supervision=band_swap, middle_quadrature=quadrature,
                  phase_span=phase_span, phase_exchange=phase_exchange, middle_phase=phase_exchange,
                  outer_split=outer_split, outer_phase=outer_split or split_exchange, split_outer_phase=split_exchange,
                  split_exchange=split_exchange, outer_redraw=outer_redraw,
                  allowed_gpus=[7, 3, 0, 2, 6])
        rt['external_releases'] = [rt[k] for k in (
            'source_root', 'classifier_root', 'dura_parent', 'w24_release_root', 'fit_root', 'wiener_shape_fit_root',
            'wiener_debias_fit_root', 'wiener_complex_fit_root', 'wiener_phase_fit_root', 'wiener_fit_root')]
        if factorized:
            rt['wiener_exact_peer_fit_root'] = str(runs / WIENER_EXACT_PEER_RUN)
            rt['external_releases'].append(rt['wiener_exact_peer_fit_root'])
        if balanced:
            rt['wiener_joint_shape_fit_root'] = str(runs / WIENER_JOINT_SHAPE_RUN)
            rt['external_releases'].append(rt['wiener_joint_shape_fit_root'])
            if not packet and not spectral:
                rt['external_releases'].append(str(runs / WIENER_JOINT_SHAPE_RUN / 'source-predictions.json'))
        if packet or spectral:
            rt['wiener_balanced_fit_root'] = str(runs / WIENER_BALANCED_RUN)
            rt['external_releases'].append(rt['wiener_balanced_fit_root'])
        if band_swap or phase_exchange or outer_split or split_exchange:
            rt['wiener_spectral_fit_root'] = str(runs / WIENER_SPECTRAL_DIRECTION_RUN)
            rt['external_releases'].append(rt['wiener_spectral_fit_root'] if
                                           quadrature or phase_span or phase_exchange or outer_split or split_exchange else
                                           str(runs / WIENER_SPECTRAL_DIRECTION_RUN / 'source-predictions.json'))
        if phase_exchange:
            rt['wiener_band_fit_root'] = str(runs / WIENER_BAND_SUPERVISION_RUN)
            rt['wiener_full_phase_fit_root'] = str(runs / WIENER_FULL_PHASE_RUN)
            rt['external_releases'].extend((rt['wiener_band_fit_root'],
                                            str(runs / WIENER_FULL_PHASE_RUN / 'source-predictions.json')))
        if outer_split or split_exchange:
            rt['wiener_band_fit_root'] = str(runs / WIENER_BAND_SUPERVISION_RUN)
            rt['wiener_middle_phase_fit_root'] = str(runs / WIENER_MIDDLE_PHASE_RUN)
            rt['external_releases'].extend((rt['wiener_band_fit_root'],
                                            str(runs / WIENER_MIDDLE_PHASE_RUN / 'source-predictions.json')))
        if split_exchange:
            rt['wiener_outer_phase_fit_root'] = str(runs / WIENER_OUTER_PHASE_RUN)
            rt['outer_split_audit_root'] = str(runs / OUTER_SPLIT_RUN)
            rt['external_releases'].extend((str(runs / WIENER_OUTER_PHASE_RUN / 'source-predictions.json'),
                                            str(runs / OUTER_SPLIT_RUN / 'source-predictions.json')))
        if outer_redraw:
            rt['outer_split_audit_root'] = str(runs / OUTER_SPLIT_RUN)
            rt['external_releases'].append(rt['outer_split_audit_root'])
        if quadrature:
            rt['band_swap_audit_root'] = str(runs / BAND_SWAP_RUN)
            rt['external_releases'].append(str(runs / BAND_SWAP_RUN / 'source-predictions.json'))
        if phase_span:
            rt['quadrature_audit_root'] = str(runs / MIDDLE_QUADRATURE_RUN)
            rt['external_releases'].append(str(runs / MIDDLE_QUADRATURE_RUN / 'source-predictions.json'))
        if packet:
            rt['training_release_root'] = str(releases / f'{TRAIN_RUN}-release')
            rt['external_releases'].append(rt['training_release_root'])
        if paired_response or factorized:
            rt['external_releases'].append(str(runs / fit_run / 'source-predictions.json'))
        release(Path.cwd(), args.output, rt, args.ssh_config)
    elif args.phase == 'dispatch':
        dispatch(args.runtime, rt, worker_module=__spec__.name, worker_file=__file__,
                 phases=('predict-audit', 'score-audit'))
    elif args.phase == 'predict-audit':
        predict(rt)
    else:
        reference = 'older' if rt.get('split_exchange', False) else 'r31' if rt.get('phase_span', False) else 'learned'
        score(rt, modes=audit_modes(rt)[0], reference=reference)


if __name__ == '__main__':
    main()
