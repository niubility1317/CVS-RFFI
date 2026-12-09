"""Train a native IQ transfer using exact source-only practical noise realizations."""

from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch import nn

from experiments.cric_dura_comparison.io import read, write
from .full_packet_views import source_role
from .w24_observation_anchor_run import (
    BATCH, DEVICE, R31_PAIRED_PRIVATE_RUN, SEED, VIEWS, as_iq, bind_redraw_simulator, components,
    dura_model, exact_shape_parent, source_contract,
)
from .w24_observation_exact_fit import PRIVATE_PANEL_SEED, exact_panels
from .w24_r31_aperture_complement import CENTER, packet_norm
from .w24_observation_residual import peer_reference
from .w24_r31_boundary_transfer import (
    BOUNDARY_ARMS, BOUNDARY_DISTILL_ARM, BOUNDARY_METRICS, BOUNDARY_OBJECTIVE, PEER_CHANNELS, BoundaryTransfer,
    source_boundary_loss,
)
from .w24_r31_crossfit_peer import CrossFittedPeer, PEER_FIT_ARMS, PEER_LEGACY_ARM
from .w24_r31_direction_dose_fit import FIT_FILE, NAMESPACE, STEPS
from .w24_r31_dose_refinement import (
    DOSE_REFINEMENT_ARM, DOSE_REFINEMENT_METRICS, DOSE_REFINEMENT_OBJECTIVE, DOSE_REFINEMENT_PARENT,
    DoseRefinementTransfer, refined_teacher,
)
from .w24_r31_dual_band import DUAL_BAND_ARM, DualBandTransfer
from .w24_r31_edge_context_fit import load_parent
from .w24_r31_fixed_dose import (
    BIAS_SPLIT_ARMS, BIAS_SPLIT_OBJECTIVE, FIXED_DOSE_ARMS, FIXED_DOSE_METRICS, FIXED_DOSE_OBJECTIVE,
    BiasSplitTransfer, FixedDoseTransfer, bias_mean_recipe, fixed_dose_teacher, inner_real, stable_bias_targets,
)
from .w24_r31_joint import (
    JOINT_ARMS, JOINT_METRICS, JOINT_OBJECTIVE, PRECISION_METRICS,
    NativeJointRestoration, source_joint_cost, source_joint_metrics,
)
from .w24_r31_local_direction import (
    LOCAL_ARMS, LOCAL_METRICS, LOCAL_OBJECTIVE, REGIONAL_ARMS, LocalDirectionTransfer, local_direction_loss,
)
from .w24_r31_native_transfer import PROPOSALS, NativeTransfer, native_budget, realize_edit
from .w24_r31_native_unroll import UNROLL_ARMS, NativeDuraUnroll
from .w24_r31_noise_cross import (
    NOISE_CROSS_ARMS, NOISE_CROSS_METRICS, NOISE_CROSS_VIEWS, NOISE_CROSS_WEIGHT,
    noise_cross_views, numpy_near, response_errors, response_loss,
)
from .w24_r31_noise_law import (
    NOISE_LAW_ARMS, NOISE_LAW_METRICS, NOISE_LAW_WEIGHT,
    NoiseLawTransfer, law_errors, noise_covariance_loss, noise_law_views,
)
from .w24_r31_packet_spectral import (
    PACKET_SPECTRAL_ARMS, PACKET_SPECTRAL_METRICS, PACKET_SPECTRAL_OBJECTIVE, PacketSpectralTransfer,
)
from .w24_r31_paired_private_fit import draw_pair, pair_batches
from .w24_r31_recorded_response import RECORDED_ARMS, RECORDED_PAIRS, RECORDED_VIEWS, donor_rows, recorded_views
from .w24_r31_recurrent_bridge import (
    REPLAY_WEIGHT, TRAJECTORY_ARMS, TRAJECTORY_FRACTIONS, TRAJECTORY_METRICS, RecurrentBandTransfer, replay_start,
)
from .w24_r31_residual_split_fit import r31_terms
from .w24_r31_rf_tangent import (
    RF_TANGENT_ARMS, RF_TANGENT_METRICS, RF_WEIGHT, RFTangentTransfer,
    observation_sigma, preserve_tangents, tangent_axes, tangent_coefficients, tangent_loss,
)
from .w24_r31_scale_training import SCALE_ARMS, noise_offset_db, scale_settings, strength_views
from .w24_r31_signal_response import SIGNAL_ARMS, SIGNAL_METRICS, SIGNAL_VIEWS, response_metrics, signal_views
from .w24_r31_source_coverage import COVERAGE_ARMS, coverage_views
from .w24_r31_structure import STRUCTURE_ARMS, STRUCTURE_METRICS, relative_structure_loss, structure_error
from .w24_r31_wavelet import (
    WAVELET_ARMS, WAVELET_LEVELS, WAVELET_METRICS, WAVELET_RELIABILITY_ARM, WAVELET_WEIGHT,
    NativeWaveletTransfer, reliability_wavelet_loss, scale_detail_errors, wavelet_loss,
)


OBJECTIVE = 'r104_native_signed_innovation_transfer_v1'
STRUCTURE_OBJECTIVE = 'r104_native_structure_transfer_v1'
ENDPOINT_ARM = 'native_exact_endpoint'
ENDPOINT_OBJECTIVE = 'r104_native_exact_endpoint_v1'
COVERAGE_OBJECTIVE = 'r104_native_envelope_coverage_v1'
UNROLL_OBJECTIVE = 'r104_native_prior_likelihood_unroll_v1'
SIGNAL_OBJECTIVE = 'r104_native_fixed_noise_signal_response_v1'
RECORDED_OBJECTIVE = 'r104_native_recorded_crossed_signal_response_v1'
SCALE_OBJECTIVE = 'r104_native_training_scale_v1'
PEER_OBJECTIVE = 'r104_native_validated_peer_transfer_v1'
NOISE_CROSS_OBJECTIVE = 'r104_native_bandwise_noise_response_v1'
TRAJECTORY_OBJECTIVE = 'r104_native_constrained_recovery_trajectory_v1'
RF_TANGENT_OBJECTIVE = 'r104_native_rf_tangent_fidelity_v1'
NOISE_LAW_OBJECTIVE = 'r104_native_simulator_noise_covariance_v1'
WAVELET_OBJECTIVE = 'r104_native_carrier_aligned_wavelet_v1'
PEER_METRICS = ('peer_support', 'peer_w24_mse', 'peer_alignment')
UNROLL_METRICS = ('stage1_w24_mse', 'observation_reference_mse', 'prior_reference_mse')
METRICS = ('parent_w24_mse', 'w24_mse', 'teacher_w24_mse', 'transfer_alignment',
           'native_update_rms', 'teacher_update_rms', 'w24_center_change_rms', 'w24_edge_change_rms')


class FrozenNativeTransfer(nn.Module):
    def __init__(self, parent, head):
        super().__init__()
        self.parent, self.head = parent, head

    def forward(self, *terms):
        observed, _, anchor, removed, active = terms
        controls = self.parent(*terms)
        base = controls[-2]
        old, radius = native_budget(base, anchor, removed)
        if isinstance(self.head, NativeDuraUnroll):
            stages = self.head.stages(observed, anchor, base, old, radius, active)
            return (*controls, *(base + stage.edit for stage in stages))
        if isinstance(self.head, DoseRefinementTransfer):
            output = self.head.details(observed, anchor, base, old, radius, active)
            return (*controls, base + output.nominal, base + output.rescaled, base + output.refined,
                    base + output.selected)
        update = self.head(observed, anchor, base, old, radius, active)
        return (*controls, base + update)


@torch.no_grad()
def example(observer, dura, threshold, parent, raw, exact, *, project_teacher=realize_edit):
    terms, scale = r31_terms(dura, observer, threshold, raw)
    observed, _, anchor, removed, active = terms
    base = parent(*terms)[-2]
    old, radius = native_budget(base, anchor, removed)
    inputs = (observed, anchor, base, old, radius, active)
    target = exact / scale - base
    teacher = project_teacher(target, base, old, radius, active)
    return inputs, target, teacher, removed, scale


@torch.no_grad()
def pack_examples(example_fn, views, *, include_scale=False):
    frames = []
    for raw, reference in views:
        inputs, target, teacher, _, scale = example_fn(raw, reference)
        fields = (*inputs, target, teacher, scale) if include_scale else (*inputs, target, teacher)
        frames.append(tuple(value.cpu() for value in fields))
    return tuple(torch.stack(values, dim=1) for values in zip(*frames, strict=True))


def examples(example_fn, primary, exact, redraw, redraw_exact=None, *, include_scale=False):
    paired_reference = exact if redraw_exact is None else redraw_exact
    return pack_examples(example_fn, ((primary, exact), (redraw, paired_reference)), include_scale=include_scale)


def bypassed_restoration(head, inputs):
    observed, _, base, _, _, active = inputs
    return torch.where(active[:, None], base + head(*inputs), observed)


@torch.no_grad()
def bias_examples(example_fn, primary, exact, redraw, *peers, reference_head, redraw_target):
    views = tuple(example_fn(raw, exact) for raw in (primary, redraw))
    fields = []
    restored = []
    scales = []
    for inputs, target, teacher, _, scale in views:
        fields.append((*inputs, target, teacher))
        if redraw_target:
            restored.append(bypassed_restoration(reference_head, inputs))
            scales.append(scale)
    if redraw_target:
        physical_peers = []
        for peer in peers:
            inputs, _, _, _, scale = example_fn(peer, exact)
            physical_peers.append(bypassed_restoration(reference_head, inputs) * scale)
        proposals = stable_bias_targets(torch.stack([view[1] for view in views], dim=1),
                                        torch.stack(restored, dim=1), torch.stack(scales, dim=1),
                                        physical_peers=physical_peers)
        fields = [(*view, proposals[:, index]) for index, view in enumerate(fields)]
    else:
        fields = [(*view, view[-2]) for view in fields]
    return tuple(torch.stack(values, dim=1).cpu() for values in zip(*fields, strict=True))


def noise_cross_examples(example_fn, primary, exact, redraw, mixed):
    return pack_examples(example_fn, tuple((wave, exact) for wave in (primary, redraw, mixed)), include_scale=True)


@torch.no_grad()
def noise_law_examples(example_fn, primary, exact, redraw, primary_law, redraw_law):
    frames = []
    for raw, law in ((primary, primary_law), (redraw, redraw_law)):
        inputs, target, teacher, _, scale = example_fn(raw, exact)
        normalized_law = law.real / scale.reshape(-1, 1, 1, 1).square()
        frames.append(tuple(value.cpu() for value in (*inputs, target, teacher, normalized_law)))
    return tuple(torch.stack(values, dim=1) for values in zip(*frames, strict=True))


def signal_examples(example_fn, primary, exact, redraw, varied, varied_exact, varied_redraw=None):
    views = ((primary, exact), (redraw, exact), (varied, varied_exact))
    if varied_redraw is not None:
        views = (*views, (varied_redraw, varied_exact))
    return pack_examples(example_fn, views, include_scale=True)


def on_device(columns):
    *inputs, target, teacher = (column.flatten(0, 1).to(DEVICE) for column in columns)
    return inputs, target, teacher


def power(wave):
    return wave.abs().square().flatten(1).mean(-1)


def transfer_head(arm):
    if arm == DOSE_REFINEMENT_ARM:
        return DoseRefinementTransfer().to(DEVICE)
    if arm in BIAS_SPLIT_ARMS:
        return BiasSplitTransfer().to(DEVICE)
    if arm in FIXED_DOSE_ARMS:
        return FixedDoseTransfer().to(DEVICE)
    if arm in PACKET_SPECTRAL_ARMS:
        return PacketSpectralTransfer().to(DEVICE)
    if arm in BOUNDARY_ARMS:
        return BoundaryTransfer(paired=BOUNDARY_ARMS[arm]).to(DEVICE)
    if arm in LOCAL_ARMS:
        return LocalDirectionTransfer(free=LOCAL_ARMS[arm], regional=arm in REGIONAL_ARMS).to(DEVICE)
    if arm in JOINT_ARMS:
        return NativeJointRestoration(calibrated=JOINT_ARMS[arm]).to(DEVICE)
    if arm in WAVELET_ARMS:
        return NativeWaveletTransfer().to(DEVICE)
    if arm in NOISE_LAW_ARMS:
        return NoiseLawTransfer(NOISE_LAW_ARMS[arm]).to(DEVICE)
    if arm in RF_TANGENT_ARMS:
        return RFTangentTransfer(RF_TANGENT_ARMS[arm]).to(DEVICE)
    if arm in TRAJECTORY_ARMS:
        return RecurrentBandTransfer().to(DEVICE)
    if arm == DUAL_BAND_ARM:
        return DualBandTransfer().to(DEVICE)
    if arm in UNROLL_ARMS:
        return NativeDuraUnroll(coupled=UNROLL_ARMS[arm]).to(DEVICE)
    if arm in PEER_FIT_ARMS:
        peer = peer_reference if arm == PEER_LEGACY_ARM else CrossFittedPeer(PEER_FIT_ARMS[arm])
        return NativeTransfer(with_peer=True, free_residual=True, peer_model=peer).to(DEVICE)
    open_head = arm in ('native_open', ENDPOINT_ARM) or transfer_structure(arm) is not None
    return NativeTransfer(with_peer=arm == 'native_peer', free_residual=open_head).to(DEVICE)


def transfer_structure(arm):
    if arm == DOSE_REFINEMENT_ARM or arm in FIXED_DOSE_ARMS or arm in BIAS_SPLIT_ARMS:
        return None
    if any(arm in family for family in (COVERAGE_ARMS, SIGNAL_ARMS, RECORDED_ARMS, SCALE_ARMS)):
        return 'envelope'
    return STRUCTURE_ARMS.get(arm)


def fit_objective(arm):
    if arm == DOSE_REFINEMENT_ARM:
        return DOSE_REFINEMENT_OBJECTIVE
    if arm in BIAS_SPLIT_ARMS:
        return BIAS_SPLIT_OBJECTIVE
    if arm in FIXED_DOSE_ARMS:
        return FIXED_DOSE_OBJECTIVE
    if arm in PACKET_SPECTRAL_ARMS:
        return PACKET_SPECTRAL_OBJECTIVE
    if arm in UNROLL_ARMS:
        return UNROLL_OBJECTIVE
    if arm == ENDPOINT_ARM:
        return ENDPOINT_OBJECTIVE
    if arm in COVERAGE_ARMS:
        return COVERAGE_OBJECTIVE
    if arm in SIGNAL_ARMS:
        return SIGNAL_OBJECTIVE
    if arm in RECORDED_ARMS:
        return RECORDED_OBJECTIVE
    if arm in PEER_FIT_ARMS:
        return PEER_OBJECTIVE
    if arm in NOISE_CROSS_ARMS:
        return NOISE_CROSS_OBJECTIVE
    if arm in TRAJECTORY_ARMS:
        return TRAJECTORY_OBJECTIVE
    if arm in RF_TANGENT_ARMS:
        return RF_TANGENT_OBJECTIVE
    if arm in NOISE_LAW_ARMS:
        return NOISE_LAW_OBJECTIVE
    if arm in BOUNDARY_ARMS:
        return BOUNDARY_OBJECTIVE
    if arm in LOCAL_ARMS:
        return LOCAL_OBJECTIVE
    if arm in JOINT_ARMS:
        return JOINT_OBJECTIVE
    if arm in WAVELET_ARMS:
        return WAVELET_OBJECTIVE
    if arm in SCALE_ARMS:
        return SCALE_OBJECTIVE
    return STRUCTURE_OBJECTIVE if arm in STRUCTURE_ARMS else OBJECTIVE


def loss(aperture, update, target, teacher, active, *, base=None, structure=None, endpoint=False):
    teacher_error = torch.log1p(power(update - teacher) / power(teacher).clamp_min(1e-4))
    combined = .5 * teacher_error
    if not endpoint:
        visible_update = aperture.aperture(update)
        visible_target = aperture.aperture(target)
        visible_error = torch.log1p(power(visible_update - visible_target) / power(visible_target).clamp_min(1e-4))
        combined = visible_error + combined
        if structure:
            parent = aperture.aperture(base)
            feasible = parent + aperture.aperture(teacher)
            combined = combined + .35 * relative_structure_loss(parent + visible_update, parent, feasible, structure)
    return (combined * active).sum() / active.sum().clamp_min(1)


def unroll_loss(aperture, stages, base, target, teacher, active):
    exact = base + target
    scale = power(target).clamp_min(1e-4)
    losses = []
    for stage, weight in zip(stages, (.4, 1.), strict=True):
        joint = loss(aperture, stage.edit, target, teacher, active, base=base, structure='envelope')
        # Give both proposals independent supervision before the consistency solve.
        fidelity = sum(torch.log1p(power(wave - exact) / scale) for wave in (stage.observation, stage.prior))
        losses.append(weight * (joint + .10 * (fidelity * active).sum() / active.sum().clamp_min(1)))
    return torch.stack(losses).sum()


def spectral_rollout_loss(aperture, head, output, inputs, target, teacher, *, supervise):
    observed, _, base, _, _, active = inputs
    first, final = output.edits
    risk = loss(aperture, final, target, teacher, active, base=base, structure='envelope')
    inter_target = .5 * (teacher + output.origin)
    risk = risk + .25 * loss(aperture, first, inter_target, inter_target, active, base=base)
    if supervise:
        noise, prior = head.source_components(output, observed, base + target, base + teacher)
        per_packet = .2 * (.5 * noise[0].log1p() + noise[1].log1p())
        per_packet = per_packet + .1 * (.5 * prior[0].log1p() + prior[1].log1p())
        risk = risk + (per_packet * active).sum() / active.sum().clamp_min(1)
    return risk


def fixed_direction_loss(aperture, output, inputs, target, teacher, *, preserve):
    _, _, base, _, _, active = inputs
    matched = fixed_dose_teacher(output, inputs, teacher) - output.origin
    increment = output.edit - output.origin
    risk = loss(aperture, increment, matched, matched, active)
    if preserve:
        parent = aperture.aperture(base + output.origin)
        estimate = aperture.aperture(base + output.edit)
        reference = aperture.aperture(base + target)
        retention = sum(relative_structure_loss(estimate, parent, reference, kind) for kind in ('phase', 'envelope'))
        risk = risk + .125 * (retention * active).sum() / active.sum().clamp_min(1)
    return risk


def bias_split_loss(aperture, output, inputs, teacher, stable_teacher, *, private_weight=0.):
    active = inputs[-1]
    full = fixed_dose_teacher(output, inputs, teacher) - output.origin
    shared = fixed_dose_teacher(output, inputs, stable_teacher) - output.origin
    final = loss(aperture, output.edit - output.origin, full, full, active)
    stable = loss(aperture, output.stable - output.origin, shared, shared, active)
    risk = final + stable
    if private_weight:
        private = full - shared
        change = output.edit - output.stable.detach()
        risk = risk + private_weight * loss(aperture, change, private, private, active)
    return risk


def refinement_gain(aperture, target, nominal, refined):
    errors = (target - nominal, target - refined)
    before, after = (power(aperture.aperture(error)) + .25 * power(error) for error in errors)
    return ((before + 1e-8).log() - (after + 1e-8).log()).clamp(-2., 2.)


def dose_refinement_loss(aperture, output, inputs, target, teacher):
    active = inputs[-1]
    matched = refined_teacher(output, inputs, teacher)
    endpoint = loss(aperture, output.refined - output.origin, target - output.origin,
                    matched - output.origin, active)
    change = matched - output.nominal
    delta = loss(aperture, output.refined - output.nominal, change, change, active)
    gain = refinement_gain(aperture, target, output.nominal, output.refined.detach())
    calibration = nn.functional.smooth_l1_loss(output.score, gain, reduction='none')
    return endpoint + .35 * delta + .25 * (calibration * active).sum() / active.sum().clamp_min(1)


@torch.no_grad()
def bias_mean_diagnostic(aperture, head, batches):
    rows = []
    packets = 0
    for columns in batches:
        inputs, _, teacher = on_device(tuple(value[:, :1] for value in columns[:-1]))
        stable_teacher = columns[-1][:, 0].to(DEVICE)
        output = head.details(*inputs)
        full = fixed_dose_teacher(output, inputs, teacher)
        stable = fixed_dose_teacher(output, inputs, stable_teacher)
        stable_error = output.stable - stable
        private = full - stable
        private_error = (output.edit - output.stable) - private
        values = torch.stack((power(aperture.aperture(stable_error)), power(aperture.aperture(private_error)),
                              power(private_error), power(private)), dim=1)
        rows.append(values[inputs[-1]].cpu())
        packets += len(teacher)
    errors = torch.cat(rows)
    if not len(errors) or not errors.isfinite().all():
        raise ValueError('Missing finite active source-U packet-bias diagnostics')
    metrics = ('stable_w24_mse', 'private_w24_mse', 'private_native_mse', 'private_target_power')
    return dict(n=packets, active=len(errors), metrics=dict(zip(metrics, errors.mean(0).tolist(), strict=True)))


def wavelet_supervision(arm, head, inputs, edit, target):
    observed, _, base, _, _, active = inputs
    frame, sigma = head.readout_frame(observed, base)
    detail_objective = reliability_wavelet_loss if arm == WAVELET_RELIABILITY_ARM else wavelet_loss
    return WAVELET_WEIGHT * detail_objective(base + edit, base + target, frame, sigma, active)


def trajectory_loss(aperture, stages, base, target, teacher, active):
    def intermediate(edit, fraction):
        partial_teacher = fraction * teacher
        return loss(aperture, edit, partial_teacher, partial_teacher, active, base=base, structure='envelope')

    endpoint = loss(aperture, stages[-1], target, teacher, active, base=base, structure='envelope')
    fractions = TRAJECTORY_FRACTIONS[-len(stages):-1]
    weights = (.2, .3)[-len(fractions):]
    return endpoint + sum(weight * intermediate(edit, fraction)
                          for weight, edit, fraction in zip(weights, stages[:-1], fractions, strict=True))


def signal_objective(aperture, base, target, update, active, scale, *, views, pairs):
    masks = active.unflatten(0, (-1, views))
    totals = []
    counts = []
    for first, varied in pairs:
        error, _ = response_metrics(aperture, base + update, base + target, scale, views=views, pair=(first, varied))
        valid = masks[:, first] & masks[:, varied]
        totals.append((torch.log1p(error) * valid).sum())
        counts.append(valid.sum())
    return torch.stack(totals).sum() / torch.stack(counts).sum().clamp_min(1)


@torch.no_grad()
def signal_diagnostic(aperture, head, grouped, pairs):
    *columns, scale = grouped
    views = scale.shape[1]
    inputs, target, teacher = on_device(columns)
    scale = scale.flatten(0, 1).to(DEVICE)
    base = inputs[2]
    expected = base + target
    restored = base + head(*inputs)
    evidence = []
    for pair in pairs:
        parent, _ = response_metrics(aperture, base, expected, scale, views=views, pair=pair)
        response, gain = response_metrics(aperture, restored, expected, scale, views=views, pair=pair)
        feasible, _ = response_metrics(aperture, base + teacher, expected, scale, views=views, pair=pair)
        evidence.append(torch.stack((parent, response, feasible, gain), dim=-1))
    return torch.stack(evidence, dim=1).cpu()


@torch.no_grad()
def noise_cross_diagnostic(aperture, head, grouped):
    *columns, scale = grouped
    inputs, _, teacher = on_device(columns)
    scale = scale.flatten(0, 1).to(DEVICE)
    residual = head(*inputs) - teacher
    args = (aperture, inputs[0], residual, inputs[-1], scale, head.chirp)
    full, valid = response_errors(*args)
    untouched, _ = response_errors(*args, untouched=True)
    return torch.cat((full, untouched), dim=-1).cpu(), valid.cpu()


@torch.no_grad()
def trajectory_diagnostic(aperture, head, grouped):
    *columns, scale = grouped
    inputs, target, teacher = on_device(columns)
    scale = scale.flatten(0, 1).to(DEVICE)
    start = replay_start(inputs, target, teacher, scale)
    stages = head.stages(*inputs)
    replayed = head.stages(*inputs, start=start)[-1]
    errors = tuple(power(aperture(target - edit)) for edit in (*stages, start, replayed))
    return torch.stack(errors, dim=-1).unflatten(0, (-1, 2)).cpu()


@torch.no_grad()
def noise_law_diagnostic(head, grouped):
    *columns, truth = grouped
    inputs, _, _ = on_device(columns)
    prediction, measured = head.laws(inputs[0], inputs[2])
    truth = truth.flatten(0, 1).to(DEVICE)
    observed_power, observed_covariance, impropriety = law_errors(measured, truth)
    estimated_power, estimated_covariance, _ = law_errors(prediction, truth)
    errors = torch.stack((observed_power, estimated_power, observed_covariance,
                          estimated_covariance, impropriety), dim=-1).mean(dim=(1, 2))
    return errors.unflatten(0, (-1, 2)).cpu()


@torch.no_grad()
def diagnostic(aperture, head, columns, *, structure=False, coverage=False, view=0):
    inputs, target, teacher = on_device(tuple(column[:, view:view + 1] for column in columns))
    unrolled = isinstance(head, NativeDuraUnroll)
    stages = head.stages(*inputs) if unrolled else ()
    joint = head.details(*inputs) if isinstance(head, NativeJointRestoration) else None
    local = head.details(*inputs) if isinstance(head, (LocalDirectionTransfer, BoundaryTransfer)) else None
    readout = joint if joint is not None else local
    spectral = head.rollout(*inputs) if isinstance(head, PacketSpectralTransfer) else None
    fixed = head.details(*inputs) if isinstance(head, FixedDoseTransfer) else None
    dose = head.details(*inputs) if isinstance(head, DoseRefinementTransfer) else None
    if dose is not None:
        actual = dose.selected
    elif stages:
        actual = stages[-1].edit
    elif spectral is not None:
        actual = spectral.edits[-1]
    elif fixed is not None:
        actual = fixed.edit
    elif readout is not None:
        actual = readout.edit
    else:
        actual = head(*inputs)
    start, update, ideal = (aperture.aperture(wave) for wave in (target, actual, teacher))
    alignment = (actual.conj() * teacher).real.sum(-1) / (actual.norm(dim=-1) * teacher.norm(dim=-1)).clamp_min(1e-10)
    center, edges = update[..., :CENTER], update[..., CENTER:]
    result = (power(start), power(start - update), power(start - ideal), alignment,
              power(actual).sqrt(), power(teacher).sqrt(), power(center).sqrt(), power(edges).sqrt())
    if structure:
        parent = aperture.aperture(inputs[2])
        feasible = parent + ideal
        result += tuple(structure_error(output, feasible, kind)
                        for kind in ('phase', 'envelope') for output in (parent, parent + update))
    if isinstance(head, NativeTransfer) and head.peer_model is not None:
        observed, anchor, base, old, radius, active = inputs
        innovations, _, confidence = head.innovations(observed, anchor, base)
        proposed = (innovations[:, :, -1] * head.chirp).flatten(-2)
        peer_edit = realize_edit(proposed, base, old, radius, active)
        peer_alignment = (peer_edit.conj() * teacher).real.sum(-1) / (peer_edit.norm(dim=-1) * teacher.norm(dim=-1)).clamp_min(1e-10)
        result += (confidence.flatten(1).mean(-1), power(start - aperture.aperture(peer_edit)), peer_alignment)
    if unrolled:
        exact = inputs[2] + target
        result += (power(start - aperture.aperture(stages[0].edit)),
                   power(stages[-1].observation - exact), power(stages[-1].prior - exact))
    if isinstance(head, RFTangentTransfer):
        observed, _, base, old, radius, active = inputs
        axes = tangent_axes(base)
        full = realize_edit(target, base, old, radius, active)
        protected = preserve_tangents(target, base, old, radius, active, axes=axes)
        exact_components = tangent_coefficients(full, axes)
        retained = exact_components.square().sum(dim=(-2, -1)) / packet_norm(full).square().clamp_min(1e-12)
        norm = observation_sigma(observed)
        before = (exact_components / norm).square().mean(1)
        after = (tangent_coefficients(actual - full, axes) / norm).square().mean(1)
        result += (power(start - aperture.aperture(full)), power(start - aperture.aperture(protected)), retained,
                   *before.unbind(-1), *after.unbind(-1))
    if isinstance(head, NativeWaveletTransfer):
        observed, _, base, *_ = inputs
        frame, sigma = head.readout_frame(observed, base)
        exact = base + target
        for wave in (base, base + actual, base + teacher):
            result += tuple(scale_detail_errors(wave, exact, frame, sigma).unbind(-1))
    if joint is not None:
        exact = inputs[2] + target
        for wave in (inputs[2], inputs[2] + actual, inputs[2] + teacher):
            result += tuple(scale_detail_errors(wave, exact, joint.frame, joint.sigma).unbind(-1))
        result += source_joint_metrics(joint, target)
    if local is not None:
        increment, desired = actual - local.baseline, teacher - local.baseline
        angle = (increment.conj() * desired).real.sum(-1)
        angle = angle / (packet_norm(increment) * packet_norm(desired)).clamp_min(1e-10)
        baseline_error = start - aperture.aperture(local.baseline)
        result += (power(baseline_error), angle, power(increment).sqrt())
        if isinstance(head, BoundaryTransfer):
            result += (power((start - update)[..., CENTER:]), power(baseline_error[..., CENTER:]))
    if spectral is not None:
        observed, _, base, *_ = inputs
        noise, prior = head.source_components(spectral, observed, base + target, base + teacher)
        increment, desired = actual - spectral.origin, teacher - spectral.origin
        alignment = (increment.conj() * desired).real.sum(-1)
        alignment = alignment / (packet_norm(increment) * packet_norm(desired)).clamp_min(1e-10)
        result += (power(start - aperture.aperture(spectral.origin)),
                   power(start - aperture.aperture(spectral.edits[0])), alignment, noise[-1], prior[-1])
    if fixed is not None:
        matched = fixed_dose_teacher(fixed, inputs, teacher)
        wanted = matched - fixed.origin
        proposed, previous = (edit - fixed.origin for edit in (actual, fixed.previous))
        length = packet_norm(wanted)
        angles = tuple(inner_real(wave, wanted)[:, 0] / (packet_norm(wave) * length).clamp_min(1e-10)
                       for wave in (previous, proposed))
        result += (power(start - aperture.aperture(fixed.previous)), power(start - aperture.aperture(matched)),
                   *angles, (power(proposed).sqrt() - power(previous).sqrt()).abs())
    if isinstance(head, BiasSplitTransfer):
        result += (power(start - aperture.aperture(fixed.stable)),)
    if dose is not None:
        matched = refined_teacher(dose, inputs, teacher) - dose.origin
        proposed = dose.refined - dose.origin
        length = packet_norm(proposed)
        aligned = inner_real(proposed, matched)[:, 0] / (length * packet_norm(matched)).clamp_min(1e-10)
        error = (length - packet_norm(dose.seed - dose.origin)).abs()
        active = inputs[-1]
        gain = refinement_gain(aperture, target, dose.nominal, dose.refined)
        result += tuple(power(start - aperture.aperture(item)) for item in (dose.nominal, dose.rescaled, dose.refined))
        result += (aligned, error, ((dose.score > 0.) & active).float(), ((gain > 0.) & active).float())
    if coverage:
        exact = inputs[2] + target
        input_snr = 10. * (power(exact).clamp_min(1e-8) / power(inputs[0] - exact).clamp_min(1e-8)).log10()
        result += (input_snr,)
    return torch.stack(result, dim=-1).cpu()


def smoke(rt, parent, head, inputs, target, teacher, removed, *, signal_group=None, signal_pairs=((0, 2),),
          cross_group=None, trajectory_group=None, law_group=None, bias_teacher=None):
    aperture = parent.aperture
    observed, anchor, base, old, radius, active = inputs
    arm = rt['r31_native_transfer']
    bias_mean = bias_mean_recipe(arm)
    structure = transfer_structure(arm)
    fixed_teacher = ()
    if isinstance(head, DoseRefinementTransfer):
        output = head.details(*inputs)
        criterion = dose_refinement_loss(aperture, output, inputs, target, teacher)
        grad, gate = torch.autograd.grad(criterion, (head.refine.direct.weight, head.choose[-1].weight))
        valid_grad = grad.isfinite().all() and grad.abs().any() and gate.isfinite().all() and gate.abs().any()
        fixed_teacher = (refined_teacher(output, inputs, teacher),)
        stage_edits = (output.nominal, output.rescaled, output.refined, output.selected)
        dose = packet_norm(output.seed - output.origin)
        if any((packet_norm(edit - output.origin) - dose).abs().max() > 2e-5
               for edit in (output.rescaled, output.refined, *fixed_teacher)):
            raise ValueError('Refinement and teacher must preserve the same feasible expanded dose')
        torch.testing.assert_close(output.rescaled, output.refined, atol=0., rtol=0.)
        torch.testing.assert_close(output.nominal, output.selected, atol=0., rtol=0.)
    elif isinstance(head, FixedDoseTransfer):
        output = head.details(*inputs)
        if isinstance(head, BiasSplitTransfer):
            criterion = bias_split_loss(aperture, output, inputs, teacher, bias_teacher,
                                        private_weight=bias_mean['private_weight'] if bias_mean else 0.)
            grad, peer = torch.autograd.grad(criterion, (head.stable[-1].weight, head.private[-1].weight))
            fixed_teacher = (fixed_dose_teacher(output, inputs, teacher), fixed_dose_teacher(output, inputs, bias_teacher))
            stage_edits = (output.edit, output.stable)
        else:
            criterion = fixed_direction_loss(aperture, output, inputs, target, teacher, preserve=FIXED_DOSE_ARMS[arm])
            grad, peer = torch.autograd.grad(criterion, (head.wave.direct.weight, head.wave.peer.in_proj_weight))
            fixed_teacher = (fixed_dose_teacher(output, inputs, teacher),)
            stage_edits = (output.edit,)
        dose = packet_norm(output.previous - output.origin)
        valid_grad = grad.abs().sum(dim=(1, 2)).gt(0).all() and peer.isfinite().all() and peer.abs().any()
        if any((packet_norm(edit - output.origin) - dose).abs().max() > 2e-5 for edit in (*stage_edits, *fixed_teacher)):
            raise ValueError('Fixed-dose geometry did not retain the original applied increment')
    elif isinstance(head, PacketSpectralTransfer):
        output = head.rollout(*inputs)
        criterion = spectral_rollout_loss(aperture, head, output, inputs, target, teacher,
                                          supervise=PACKET_SPECTRAL_ARMS[arm])
        grad, time, chirp = torch.autograd.grad(
            criterion, (head.readout.weight, head.context.time.in_proj_weight, head.context.chirp.in_proj_weight))
        valid_grad = (grad.abs().sum(dim=-1).gt(0).all() and time.isfinite().all() and time.abs().any()
                      and chirp.isfinite().all() and chirp.abs().any())
        stage_edits = output.edits
    elif isinstance(head, NativeDuraUnroll):
        stages = head.stages(*inputs)
        criterion = unroll_loss(aperture, stages, base, target, teacher, active)
        grad, precision_grad = torch.autograd.grad(criterion, (head.wave.direct.weight, head.precision[-1].weight))
        solver_rows = precision_grad if head.coupled else precision_grad[:2]
        valid_grad = (solver_rows.isfinite().all() and solver_rows.abs().sum(dim=-1).gt(0.).all()
                      and grad[:2].abs().any() and grad[2:].abs().any())
        stage_edits = tuple(stage.edit for stage in stages)
    elif isinstance(head, RecurrentBandTransfer):
        stage_edits = head.stages(*inputs)
        criterion = trajectory_loss(aperture, stage_edits, base, target, teacher, active)
        grad, *branch_gradients = torch.autograd.grad(
            criterion, (head.gain.output.weight, head.near.output.weight, head.far.output.weight,
                        head.context.output.weight))
        valid_grad = all(gradient.isfinite().all() and gradient.abs().any()
                         for gradient in (grad, *branch_gradients))
    elif isinstance(head, NativeJointRestoration):
        output = head.details(*inputs)
        criterion = loss(aperture, output.edit, target, teacher, active, base=base, structure=structure)
        criterion = criterion + source_joint_cost(output, target, active)
        weights = (head.prior.weight, head.context[0].time.in_proj_weight, head.context[-1].chirp.in_proj_weight)
        if head.variances is not None:
            weights += (head.variances.weight,)
        grad, *shared_gradients = torch.autograd.grad(criterion, weights)
        valid_grad = all(g.isfinite().all() and g.abs().any() for g in (grad, *shared_gradients))
        if head.variances is not None:
            valid_grad = valid_grad and shared_gradients[-1].abs().sum(dim=-1).gt(0).all()
        stage_edits = (output.edit,)
    elif isinstance(head, LocalDirectionTransfer):
        output = head.details(*inputs)
        criterion = loss(aperture, output.edit, target, teacher, active, base=base, structure=structure)
        criterion = criterion + local_direction_loss(output, teacher, active, balanced=REGIONAL_ARMS.get(arm, False))
        weights = (head.gain.weight, head.context.time.in_proj_weight, head.context.chirp.in_proj_weight)
        if head.free is not None:
            weights += (head.free.weight,)
        if head.regional_gain is not None:
            weights += tuple(layer.weight for layer in head.regional_gain)
        grad, *gradients = torch.autograd.grad(criterion, weights)
        valid_grad = all(g.isfinite().all() and g.abs().any() for g in (grad, *gradients))
        stage_edits = (output.edit,)
    elif isinstance(head, BoundaryTransfer):
        output = head.details(*inputs)
        criterion = loss(aperture, output.edit, target, teacher, active, base=base, structure=structure)
        criterion = criterion + source_boundary_loss(aperture, head, output, inputs, teacher,
                                                    distill=arm == BOUNDARY_DISTILL_ARM)
        grad, stem = torch.autograd.grad(criterion, (head.output.weight, head.stem.weight))
        valid_grad = stem.isfinite().all() and stem.abs().any() and grad.abs().any()
        if head.paired:
            valid_grad = valid_grad and stem[:, PEER_CHANNELS].abs().any()
        stage_edits = (output.edit,)
    else:
        update = head(*inputs)
        criterion = loss(aperture, update, target, teacher, active, base=base, structure=structure, endpoint=arm == ENDPOINT_ARM)
        grad, = torch.autograd.grad(criterion, head.gain.output.weight, retain_graph=bool(structure))
        if structure:
            parent_readout = aperture.aperture(base)
            structure_component = relative_structure_loss(parent_readout + aperture.aperture(update), parent_readout,
                                                           parent_readout + aperture.aperture(teacher), structure)
            structure_grad, = torch.autograd.grad((structure_component * active).sum(), head.gain.output.weight)
            if not structure_grad.isfinite().all() or not structure_grad.abs().any():
                raise ValueError('Native structural objective has no finite nonzero source gradient')
        direct_grad = grad[2 * PROPOSALS:] if head.free_residual else grad
        valid_grad = direct_grad.abs().any()
        stage_edits = (update,)
    rf_mode = RF_TANGENT_ARMS.get(arm)
    if rf_mode == 'preserve':
        axes = tangent_axes(base)
        if any(tangent_coefficients(edit, axes).abs().amax() > 2e-5 for edit in (stage_edits[0], teacher)):
            raise ValueError('Protected RF coordinates changed during native recovery')
    elif rf_mode == 'estimate':
        supervised = tangent_loss(observed, base, head(*inputs), teacher, active)
        moment_grad, = torch.autograd.grad(supervised, head.moments[-1].weight)
        if not moment_grad.isfinite().all() or not moment_grad.abs().any():
            raise ValueError('The supervised RF branch has no finite nonzero source gradient')
    if signal_group is not None:
        *columns, scale = signal_group
        views = scale.shape[1]
        paired, paired_target, _ = on_device(columns)
        scale = scale.flatten(0, 1).to(DEVICE)
        response = signal_objective(aperture.aperture, paired[2], paired_target, head(*paired), paired[-1], scale,
                                    views=views, pairs=signal_pairs)
        response_grad, = torch.autograd.grad(response, head.gain.output.weight)
        if not response_grad.isfinite().all() or not response_grad.abs().any():
            raise ValueError('Fixed-noise source signal response has no finite nonzero source gradient')
    if cross_group is not None:
        *columns, scale = cross_group
        paired, _, paired_teacher = on_device(columns)
        response = response_loss(aperture.aperture, paired[0], head(*paired) - paired_teacher, paired[-1],
                                 scale.flatten(0, 1).to(DEVICE), head.chirp,
                                 untouched=NOISE_CROSS_ARMS[arm] == 'untouched')
        weights = (head.gain.output.weight,)
        if arm == DUAL_BAND_ARM:
            weights += (head.near.output.weight, head.far.output.weight)
        gradients = torch.autograd.grad(response, weights)
        if any(not gradient.isfinite().all() or not gradient.abs().any() for gradient in gradients):
            raise ValueError('Bandwise source noise response has no finite nonzero source gradient')
    if trajectory_group is not None:
        *columns, scale = trajectory_group
        paired, paired_target, paired_teacher = on_device(columns)
        scale = scale.flatten(0, 1).to(DEVICE)
        start = replay_start(paired, paired_target, paired_teacher, scale)
        replayed = head.stages(*paired, start=start)
        _, _, paired_base, paired_old, paired_radius, paired_active = paired
        replay_risk = trajectory_loss(aperture, replayed, paired_base, paired_target, paired_teacher, paired_active)
        replay_grad, = torch.autograd.grad(replay_risk, head.context.output.weight)
        replay_excess = torch.stack([packet_norm(paired_old + edit) - paired_radius for edit in (start, *replayed)])
        if (not replay_grad.isfinite().all() or not replay_grad.abs().any()
                or not replay_excess.isfinite().all() or replay_excess.max() > 2e-5
                or not (start - TRAJECTORY_FRACTIONS[0] * paired_teacher).abs().any()):
            raise ValueError('Replayed trajectory must stay within the budget and have a real source gradient')
    law_mode = NOISE_LAW_ARMS.get(arm)
    if law_group is not None:
        *columns, law = law_group
        paired, _, _ = on_device(columns)
        prediction, _ = head.laws(paired[0], paired[2])
        truth = law.flatten(0, 1).to(DEVICE)
        calibration = noise_covariance_loss(prediction, truth, mode=law_mode)
        covariance_grad, = torch.autograd.grad(calibration, head.covariance[-1].weight)
        if (not truth.isfinite().all() or not truth[..., 0].gt(0.).all()
                or not covariance_grad.isfinite().all() or not covariance_grad.abs().any()
                or (law_mode == 'improper' and not covariance_grad[1:].abs().any())):
            raise ValueError('Known source noise covariance must train each active calibration component')
    wavelet_probe = arm in WAVELET_ARMS
    if wavelet_probe:
        edit = head(*inputs)
        criterion = loss(aperture, edit, target, teacher, active, base=base, structure=structure)
        if WAVELET_ARMS[arm]:
            criterion = criterion + wavelet_supervision(arm, head, inputs, edit, target)
        branches = (head.wavelet.coarse, *head.wavelet.details)
        gradients = torch.autograd.grad(criterion, tuple(branch.output.weight for branch in branches))
        if any(not gradient.isfinite().all() or not gradient.abs().any() for gradient in gradients):
            raise ValueError('Every native wavelet scale must have a finite nonzero source gradient')
    probe = realize_edit(target, base, old, radius, active)
    off = (*inputs[:-1], torch.zeros_like(active))
    if isinstance(head, NativeDuraUnroll):
        bypass = any(stage.edit.any() for stage in head.stages(*off))
    elif isinstance(head, RecurrentBandTransfer):
        bypass = any(edit.any() for edit in head.stages(*off))
    else:
        bypass = head(*off).any()
    budget_excess = torch.stack(tuple(packet_norm(base + edit - anchor) - .5 * packet_norm(removed)
                                      for edit in (probe, *stage_edits, *fixed_teacher))).max()
    if (bypass or not probe.abs().any() or not grad.isfinite().all() or not valid_grad
            or not budget_excess.isfinite() or budget_excess > 2e-5):
        raise ValueError('Native transfer failed feasible teacher, real gradient, budget, or bypass')
    write(Path(rt['run_root']) / 'smoke.json', dict(status='PASS', source_role='U_s',
          transfer_arm=rt['r31_native_transfer'], native_budget=True, bypass=True, gradient=True,
          fixed_noise_redraw=True, budget_excess=float(budget_excess), target_reads=0, F_reads=0,
          structural_gradient=bool(structure), source_coverage=COVERAGE_ARMS.get(arm),
          signal_response_probe=signal_group is not None,
          noise_cross_probe=cross_group is not None,
          trajectory_replay_probe=trajectory_group is not None,
          rf_tangent_probe=rf_mode,
          noise_law_probe=law_mode,
          wavelet_probe=WAVELET_LEVELS if wavelet_probe else None,
          joint_precision_probe=JOINT_ARMS.get(arm),
          local_direction_probe=LOCAL_ARMS.get(arm),
          regional_balance_probe=REGIONAL_ARMS.get(arm),
          boundary_peer_probe=BOUNDARY_ARMS.get(arm),
          boundary_distill_probe=arm == BOUNDARY_DISTILL_ARM,
          spectral_supervision_probe=PACKET_SPECTRAL_ARMS.get(arm),
          fixed_dose_structure_probe=FIXED_DOSE_ARMS.get(arm),
          bias_split_probe=BIAS_SPLIT_ARMS.get(arm), bias_mean_recipe=bias_mean,
          dose_refinement_probe=arm == DOSE_REFINEMENT_ARM,
          unrolled_stages=len(stage_edits)))
    print('R31_NATIVE_TRANSFER_SMOKE PASS', rt['r31_native_transfer'], flush=True)


def fit(rt):
    root, source = (Path(rt[key]) for key in ('run_root', 'source_root'))
    arm = rt['r31_native_transfer']
    structure = transfer_structure(arm)
    coverage = COVERAGE_ARMS.get(arm)
    source_scale = scale_settings(arm)
    recorded = arm in RECORDED_ARMS
    signal = recorded or arm in SIGNAL_ARMS
    cross = NOISE_CROSS_ARMS.get(arm)
    trajectory = arm in TRAJECTORY_ARMS
    rf_mode = RF_TANGENT_ARMS.get(arm)
    law_mode = NOISE_LAW_ARMS.get(arm)
    bias_mode = BIAS_SPLIT_ARMS.get(arm)
    bias_mean = bias_mean_recipe(arm)
    use_scales = bool(signal or cross or trajectory)
    extra_column = bool(use_scales or law_mode or bias_mode)
    signal_weight = .35 if RECORDED_ARMS.get(arm) else SIGNAL_ARMS.get(arm)
    if recorded and not RECORDED_ARMS[arm]:
        signal_weight = 0.
    signal_pairs = RECORDED_ARMS[arm] if recorded else ((0, 2),)
    signal_probe_pairs = RECORDED_PAIRS if recorded else ((0, 2),)
    views = NOISE_CROSS_VIEWS if cross else RECORDED_VIEWS if recorded else SIGNAL_VIEWS if signal else 2
    contract = source_contract(source)
    data, receivers, ids, _ = source_role(source, contract, 'U_s')
    observer, threshold = exact_shape_parent(rt, contract)
    observer.requires_grad_(False)
    dura = dura_model(Path(rt['dura_parent']), contract, DEVICE).eval().requires_grad_(False)
    parent = load_parent(rt, contract)
    copies = source_scale['panel_multiplier'] if source_scale else 1
    updates = STEPS * source_scale['step_multiplier'] if source_scale else STEPS
    panels, heldout, _ = (exact_panels(receivers, private=True, expand_private=True, private_copies=copies)
                          if copies > 1 else exact_panels(receivers, private=True))
    index = panels[-1, 0]
    item = (ids[index], receivers[index], data[index])
    if source_scale:
        items = ((ids[i], receivers[i], data[i]) for i in panels[-1])
        item = next(packet for packet in items if noise_offset_db(VIEWS[-1], packet) != 0)
    primary, reference = components(NAMESPACE, VIEWS[-1], item)
    bind_redraw_simulator(rt['release_root'])
    raw, exact, redraw = draw_pair(VIEWS[-1], item)
    if not np.array_equal(primary, raw) or not np.array_equal(reference, exact) or np.array_equal(raw, redraw):
        raise ValueError('The fixed-action redraw must preserve the primary observation and reference')
    view_builder = draw_pair
    if source_scale:
        scaled_builder = partial(strength_views, draw=draw_pair)
        factual, known, scaled = scaled_builder(VIEWS[-1], item)
        offset_db = noise_offset_db(VIEWS[-1], item)
        expected = (redraw - exact) * 10. ** (offset_db / 20.)
        if (not np.array_equal(primary, factual) or not np.array_equal(reference, known) or np.array_equal(scaled, redraw)
                or not np.isfinite(scaled).all() or not np.allclose(scaled - known, expected, rtol=2e-5, atol=2e-6)):
            raise ValueError('Noise-level training must preserve the factual observation and noiseless reference')
        if SCALE_ARMS[arm][1]:
            view_builder = scaled_builder
    if bias_mean:
        redraw_count = bias_mean['redraw_count']
        view_builder = partial(draw_pair, redraw_count=redraw_count)
        current, know, *draws = view_builder(VIEWS[-1], item)
        if (len(draws) != redraw_count or not np.array_equal(current, raw) or not np.array_equal(know, exact)
                or not np.array_equal(draws[0], redraw)
                or not all(np.isfinite(draw).all() for draw in draws)
                or len({draw.tobytes() for draw in (current, *draws)}) != redraw_count + 1):
            raise ValueError('The source ensemble must keep the registered packet and independent fixed-action draws')
    if cross:
        view_builder = partial(noise_cross_views, draw=scaled_builder)
        first, known, second, mixed = view_builder(VIEWS[-1], item)
        near_change, far_change = mixed - second, mixed - first
        if (not np.array_equal(first, primary) or not np.array_equal(known, reference)
                or not np.array_equal(second, scaled) or not np.isfinite(mixed).all()
                or np.array_equal(mixed, first) or np.array_equal(mixed, second)
                or not np.allclose(numpy_near(far_change), 0, atol=2e-6)
                or not np.allclose(near_change, numpy_near(near_change), rtol=0, atol=2e-6)):
            raise ValueError('Crossed noise must keep the registered signal and change one band per contrast')
    if law_mode:
        view_builder = noise_law_views
        first, known, second, primary_law, redraw_law = view_builder(VIEWS[-1], item)
        pseudopower = np.linalg.norm(primary_law[..., 1:], axis=-1)
        if (not np.array_equal(first, primary) or not np.array_equal(known, reference)
                or not np.array_equal(second, scaled) or not np.isfinite(primary_law).all()
                or not np.all(primary_law[..., 0] > 0.) or np.any(pseudopower >= primary_law[..., 0])
                or not np.allclose(redraw_law, primary_law * 10. ** (offset_db / 10.), rtol=2e-6, atol=2e-8)):
            raise ValueError('Analytic noise covariance must match the fixed-action views and squared noise scale')
    if coverage:
        view_builder = partial(coverage_views, coverage=coverage)
        factual, factual_reference, augmented, augmented_reference = view_builder(VIEWS[-1], item)
        if (not np.array_equal(factual, primary) or not np.array_equal(factual_reference, reference)
                or np.array_equal(augmented_reference, reference) or np.array_equal(augmented, redraw)
                or not np.isfinite(augmented_reference).all() or not np.isfinite(augmented).all()):
            raise ValueError('Coverage replay must keep the registered primary and a changed valid auxiliary operator')
    if recorded:
        donor_by_id = {}
        for rows, donor_seed in ((panels.ravel(), SEED + 125), (heldout, SEED + 126)):
            donors = donor_rows(rows, receivers, donor_seed)
            donor_by_id.update(zip(ids[rows], donors, strict=True))

        def view_builder(scene, packet):
            return recorded_views(scene, packet, donor=data[donor_by_id[packet[0]]])
    elif signal:
        view_builder = partial(signal_views, draw=draw_pair)
    if signal:
        first, known, second, varied, varied_exact, *crossed = view_builder(VIEWS[-1], item)
        if (not np.array_equal(first, primary) or not np.array_equal(known, reference)
                or not np.array_equal(second, redraw) or np.array_equal(varied_exact, known)
                or not np.isfinite(varied).all() or not np.isfinite(varied_exact).all()
                or not np.allclose(varied - varied_exact, first - known, rtol=2e-5, atol=2e-6)):
            raise ValueError('Signal intervention must preserve the primary additive noise and both standard exposures')
        if recorded and not np.allclose(crossed[0] - varied_exact, second - known, rtol=2e-5, atol=2e-6):
            raise ValueError('Recorded signal intervention must also preserve the independent noise realization')
    torch.manual_seed(SEED)
    head = transfer_head(arm)
    local_parent = None
    boundary_parent = None
    if arm in LOCAL_ARMS:
        from .w24_r31_joint_oracle import frozen_joint

        checkpoint = Path(rt['local_direction_parent'])
        head.baseline = frozen_joint(checkpoint, contract)
        local_parent = checkpoint.name
    if arm in BOUNDARY_ARMS or arm in PACKET_SPECTRAL_ARMS:
        head.baseline = frozen_regional_head(rt, contract)
        boundary_parent = Path(rt['boundary_parent_root']).name
    if arm in FIXED_DOSE_ARMS:
        head.spectral = frozen_spectral_direction_parent(rt, contract)
    if bias_mode:
        bias_parent_rt = dict(rt, run_root=rt['fixed_bias_parent'],
                              r31_native_transfer='native_spectral_fixed_dose_structure')
        bias_parent = frozen_transfer(bias_parent_rt, contract).head
        head.spectral.load_state_dict(bias_parent.spectral.state_dict())
        head.wave.load_state_dict(bias_parent.wave.state_dict())
    refinement_source = None
    if arm == DOSE_REFINEMENT_ARM:
        from .w24_observation_anchor_run import R31_TRANSFER_RUNS

        ref = Path(rt['dose_refinement_parent'])
        if ref.name != R31_TRANSFER_RUNS[DOSE_REFINEMENT_PARENT]:
            raise ValueError('Unexpected nominal checkpoint for dose refinement')
        refinement_source = frozen_transfer(dict(rt, run_root=str(ref), r31_native_transfer=DOSE_REFINEMENT_PARENT),
                                            contract).head
        head.nominal.load_state_dict(refinement_source.state_dict())
    trainable = sum(p.numel() for p in head.parameters() if p.requires_grad)
    example_fn = partial(example, observer, dura, threshold, parent)
    if rf_mode == 'preserve':
        example_fn = partial(example_fn, project_teacher=preserve_tangents)
    build = partial(noise_cross_examples if cross else signal_examples if signal else examples, example_fn)
    if law_mode:
        build = partial(noise_law_examples, example_fn)
    if trajectory:
        build = partial(build, include_scale=True)
    training_examples = (partial(bias_examples, example_fn, reference_head=bias_parent,
                                 redraw_target=bias_mode != 'direct') if bias_mode else build)
    with ThreadPoolExecutor(max_workers=6) as pool:
        smoke_rows = ((ids[i], receivers[i], data[i]) for i in panels[-1, :BATCH])
        probes = list(pool.map(partial(view_builder, VIEWS[-1]), smoke_rows))
        smoke_pairs = [group[2:] if coverage else group[:2] for group in probes]
        probe, probe_reference = (as_iq(np.stack(column)) for column in zip(*smoke_pairs, strict=True))
        group = (build(*(as_iq(np.stack(column)) for column in zip(*probes, strict=True)))
                 if extra_column and not bias_mode else None)
        smoke_examples = example_fn(probe, probe_reference)
        if refinement_source is not None:
            with torch.no_grad():
                inputs = smoke_examples[0]
                torch.testing.assert_close(head.details(*inputs).nominal, refinement_source(*inputs), atol=0., rtol=0.)
        bias_teacher = None
        if bias_mode:
            probe_columns = training_examples(*(as_iq(np.stack(column)) for column in zip(*probes, strict=True)))
            bias_teacher = probe_columns[-1][:, 0].to(DEVICE)
            with torch.no_grad():
                smoke_inputs, target = smoke_examples[:2]
                output = head.details(*smoke_inputs)
                torch.testing.assert_close(output.edit, bias_parent(*smoke_inputs), atol=0., rtol=0.)
                matched = fixed_dose_teacher(output, smoke_inputs, bias_teacher)
                direct = fixed_dose_teacher(output, smoke_inputs, target)
                different = bool((matched - direct).abs().max() > 1e-6)
                if different != (bias_mode != 'direct'):
                    raise ValueError('Stable-bias supervision does not match the registered source recipe')
        smoke(rt, parent, head, *smoke_examples[:4], signal_group=group if signal else None,
              signal_pairs=signal_probe_pairs, cross_group=group if cross else None,
              trajectory_group=group if trajectory else None, law_group=group if law_mode else None,
              bias_teacher=bias_teacher)
        batches = partial(pair_batches, training_examples, data, ids, receivers, view_builder=view_builder)
        cache = []
        for scene, rows in zip(VIEWS, panels, strict=True):
            cache.append(tuple(torch.cat(column) for column in zip(*batches(scene, rows, pool), strict=True)))
            print('R31_NATIVE_TRANSFER_CACHE', scene, len(rows), flush=True)

    rng = np.random.default_rng(PRIVATE_PANEL_SEED + 94)
    optimizer = torch.optim.AdamW(head.parameters(), lr=2e-4, weight_decay=1e-4)
    for step in range(1, updates + 1):
        columns = cache[(step - 1) % len(VIEWS)]
        index = torch.tensor(rng.choice(len(columns[0]), BATCH, replace=False).tolist(), dtype=torch.long)
        selected = tuple(column[index] for column in columns)
        inputs, target, teacher = on_device(selected[:-1] if extra_column else selected)
        optimizer.zero_grad(set_to_none=True)
        if arm == DOSE_REFINEMENT_ARM:
            risk = dose_refinement_loss(parent.aperture, head.details(*inputs), inputs, target, teacher)
        elif bias_mode:
            output = head.details(*inputs)
            stable_teacher = selected[-1].flatten(0, 1).to(DEVICE)
            risk = bias_split_loss(parent.aperture, output, inputs, teacher, stable_teacher,
                                   private_weight=bias_mean['private_weight'] if bias_mean else 0.)
        elif isinstance(head, FixedDoseTransfer):
            output = head.details(*inputs)
            risk = fixed_direction_loss(parent.aperture, output, inputs, target, teacher, preserve=FIXED_DOSE_ARMS[arm])
        elif isinstance(head, PacketSpectralTransfer):
            output = head.rollout(*inputs)
            risk = spectral_rollout_loss(parent.aperture, head, output, inputs, target, teacher,
                                         supervise=PACKET_SPECTRAL_ARMS[arm])
        elif isinstance(head, NativeDuraUnroll):
            risk = unroll_loss(parent.aperture, head.stages(*inputs), inputs[2], target, teacher, inputs[-1])
        elif trajectory:
            risk = trajectory_loss(parent.aperture, head.stages(*inputs), inputs[2], target, teacher, inputs[-1])
            if TRAJECTORY_ARMS[arm]:
                start = replay_start(inputs, target, teacher, selected[-1].flatten(0, 1).to(DEVICE))
                replayed = head.stages(*inputs, start=start)
                risk = risk + REPLAY_WEIGHT * trajectory_loss(parent.aperture, replayed, inputs[2], target, teacher, inputs[-1])
        elif law_mode:
            update, prediction, _ = head.details(*inputs)
            waveform = loss(parent.aperture, update, target, teacher, inputs[-1], base=inputs[2], structure=structure)
            law = selected[-1].flatten(0, 1).to(DEVICE)
            risk = waveform + NOISE_LAW_WEIGHT * noise_covariance_loss(prediction, law, mode=law_mode)
        elif isinstance(head, NativeJointRestoration):
            output = head.details(*inputs)
            risk = loss(parent.aperture, output.edit, target, teacher, inputs[-1], base=inputs[2], structure=structure)
            risk = risk + source_joint_cost(output, target, inputs[-1])
        elif isinstance(head, LocalDirectionTransfer):
            output = head.details(*inputs)
            risk = loss(parent.aperture, output.edit, target, teacher, inputs[-1], base=inputs[2], structure=structure)
            risk = risk + local_direction_loss(output, teacher, inputs[-1], balanced=REGIONAL_ARMS.get(arm, False))
        elif isinstance(head, BoundaryTransfer):
            output = head.details(*inputs)
            risk = loss(parent.aperture, output.edit, target, teacher, inputs[-1], base=inputs[2], structure=structure)
            risk = risk + source_boundary_loss(parent.aperture, head, output, inputs, teacher,
                                               distill=arm == BOUNDARY_DISTILL_ARM)
        else:
            update = head(*inputs)
            risk = loss(parent.aperture, update, target, teacher, inputs[-1], base=inputs[2],
                        structure=structure, endpoint=arm == ENDPOINT_ARM)
            if signal_weight:
                scale = selected[-1].flatten(0, 1).to(DEVICE)
                response = signal_objective(parent.aperture.aperture, inputs[2], target, update, inputs[-1], scale,
                                            views=views, pairs=signal_pairs)
                risk = risk + signal_weight * response
            if cross in ('full', 'untouched'):
                scale = selected[-1].flatten(0, 1).to(DEVICE)
                response = response_loss(parent.aperture.aperture, inputs[0], update - teacher, inputs[-1],
                                         scale, head.chirp, untouched=cross == 'untouched')
                risk = risk + NOISE_CROSS_WEIGHT * response
            if rf_mode == 'estimate':
                risk = risk + RF_WEIGHT * tangent_loss(inputs[0], inputs[2], update, teacher, inputs[-1])
            if WAVELET_ARMS.get(arm, False):
                risk = risk + wavelet_supervision(arm, head, inputs, update, target)
        risk.backward()
        nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        if step <= 2 or step % (1024 if source_scale else 512) == 0:
            print('R31_NATIVE_TRANSFER_UPDATE', step, float(risk.detach()), flush=True)
    del cache
    with (root / FIT_FILE).open('xb') as stream:
        torch.save(head.state_dict(), stream)
    head.eval().requires_grad_(False)
    evidence = {}
    varied_evidence = {}
    signal_evidence = {}
    response_by_noise = {}
    cross_evidence = {}
    trajectory_evidence = {}
    law_evidence = {}
    compare_levels = bool(coverage or source_scale)
    holdout_views = scaled_builder if source_scale and not (cross or law_mode) else view_builder
    batches = partial(pair_batches, build, data, ids, receivers, view_builder=holdout_views)
    bias_evidence = None
    with ThreadPoolExecutor(max_workers=6) as pool:
        for scene in (VIEWS[0], VIEWS[1], VIEWS[-1]):
            slices = []
            responses = []
            noise_responses = []
            trajectories = []
            laws = []
            for column in batches(scene, heldout, pool):
                if signal and scene != VIEWS[0]:
                    responses.append(signal_diagnostic(parent.aperture.aperture, head, column, signal_probe_pairs))
                if cross and scene != VIEWS[0]:
                    noise_responses.append(noise_cross_diagnostic(parent.aperture.aperture, head, column))
                if trajectory and scene != VIEWS[0]:
                    trajectories.append(trajectory_diagnostic(parent.aperture.aperture, head, column))
                if law_mode and scene != VIEWS[0]:
                    laws.append(noise_law_diagnostic(head, column))
                measures = tuple(diagnostic(parent.aperture, head, column[:-1] if extra_column and not bias_mode else column,
                                            structure=bool(structure),
                                            coverage=compare_levels, view=view) for view in range(2 if compare_levels else 1))
                slices.append(torch.stack(measures, dim=1))
            rows = torch.cat(slices)
            if not rows.isfinite().all():
                raise ValueError('Nonfinite source-U native transfer diagnostics')
            evidence[scene] = dict(n=len(rows), mean=rows[:, 0].mean(0).tolist())
            if compare_levels:
                varied_evidence[scene] = dict(n=len(rows), mean=rows[:, 1].mean(0).tolist())
            if responses:
                differences = torch.cat(responses)
                if not differences.isfinite().all():
                    raise ValueError('Nonfinite source-U fixed-noise signal response')
                by_noise = differences.mean(0)
                signal_evidence[scene] = dict(n=len(differences), mean=by_noise.mean(0).tolist())
                if recorded:
                    response_by_noise[scene] = dict(n=len(differences), means=by_noise.tolist())
            if noise_responses:
                differences, valid = (torch.cat(field) for field in zip(*noise_responses, strict=True))
                counts = valid.sum(0)
                mask = valid.repeat(1, 2)
                if not differences.isfinite().all() or not counts.gt(0).all():
                    raise ValueError('Missing finite source-U responses to both bandwise noise changes')
                cross_evidence[scene] = dict(n=len(differences), active=counts.tolist(),
                                             mean=((differences * mask).sum(0) / counts.repeat(2)).tolist())
            if trajectories:
                destinations = torch.cat(trajectories)
                if not destinations.isfinite().all():
                    raise ValueError('Nonfinite source-U recovery trajectory')
                trajectory_evidence[scene] = dict(n=len(destinations), mean=destinations.mean(0).tolist())
            if laws:
                estimated_laws = torch.cat(laws)
                if not estimated_laws.isfinite().all():
                    raise ValueError('Nonfinite source-U noise law diagnostics')
                law_evidence[scene] = dict(n=len(estimated_laws), mean=estimated_laws.mean(0).tolist())
        if bias_mean:
            source_ensemble = pair_batches(training_examples, data, ids, receivers, VIEWS[-1], heldout, pool,
                                           view_builder=view_builder)
            bias_evidence = bias_mean_diagnostic(parent.aperture, head, source_ensemble)
    metrics = (*METRICS, *STRUCTURE_METRICS) if structure else METRICS
    if arm in UNROLL_ARMS:
        metrics = (*metrics, *UNROLL_METRICS)
    if arm in PEER_FIT_ARMS:
        metrics = (*metrics, *PEER_METRICS)
    if rf_mode:
        metrics = (*metrics, *RF_TANGENT_METRICS)
    if arm in WAVELET_ARMS:
        metrics = (*metrics, *WAVELET_METRICS)
    if arm in JOINT_ARMS:
        metrics = (*metrics, *WAVELET_METRICS, *JOINT_METRICS)
        if JOINT_ARMS[arm]:
            metrics = (*metrics, *PRECISION_METRICS)
    if arm in LOCAL_ARMS:
        metrics = (*metrics, *LOCAL_METRICS)
    if arm in BOUNDARY_ARMS:
        metrics = (*metrics, *BOUNDARY_METRICS)
    if arm in PACKET_SPECTRAL_ARMS:
        metrics = (*metrics, *PACKET_SPECTRAL_METRICS)
    if arm in FIXED_DOSE_ARMS or bias_mode:
        metrics = (*metrics, *FIXED_DOSE_METRICS)
    if bias_mode:
        metrics = (*metrics, 'bias_stable_w24_mse')
    if arm == DOSE_REFINEMENT_ARM:
        metrics = (*metrics, *DOSE_REFINEMENT_METRICS)
    holdout = dict(metrics=list(metrics), arm=arm, by_scene=evidence, target_reads=0)
    if compare_levels:
        holdout.update(metrics=[*metrics, 'input_snr_db'], by_scene_varied=varied_evidence)
    if signal:
        holdout.update(signal_metrics=list(SIGNAL_METRICS), signal_by_scene=signal_evidence)
    if recorded:
        holdout['signal_by_noise'] = response_by_noise
    if cross:
        holdout.update(noise_response_metrics=list(NOISE_CROSS_METRICS), noise_response_by_scene=cross_evidence)
    if trajectory:
        holdout.update(trajectory_metrics=list(TRAJECTORY_METRICS), trajectory_by_scene=trajectory_evidence)
    if law_mode:
        holdout.update(noise_law_metrics=list(NOISE_LAW_METRICS), noise_law_by_scene=law_evidence)
    if bias_evidence is not None:
        holdout['bias_mean_low_urban'] = bias_evidence
    write(root / 'source-u-holdout.json', holdout)
    write(root / 'fit.json', dict(status='SOURCE_FROZEN', objective=fit_objective(arm), transfer_arm=arm,
          source_role='U_s', source_contract=contract['protocol'], parent=R31_PAIRED_PRIVATE_RUN,
          seed=SEED, steps=updates, physical_packets=panels.size, heldout_packets=len(heldout),
          views_per_packet=views,
          parameters=sum(p.numel() for p in head.parameters()), F_reads=0, TX_reads=0, V_reads=0, target_reads=0,
          source_coverage=coverage, signal_response_weight=signal_weight,
          recorded_response_pairs=RECORDED_ARMS.get(arm), source_scale=source_scale, peer_taps=PEER_FIT_ARMS.get(arm),
          noise_cross=cross, trajectory_replay=TRAJECTORY_ARMS.get(arm), rf_tangent_mode=rf_mode, noise_law_mode=law_mode,
          wavelet_detail_supervision=WAVELET_ARMS.get(arm), wavelet_reliability=arm == WAVELET_RELIABILITY_ARM,
          joint_precision=JOINT_ARMS.get(arm), local_direction=LOCAL_ARMS.get(arm),
          local_direction_parent=local_parent, trainable_parameters=trainable, regional_balance=REGIONAL_ARMS.get(arm),
          boundary_parent=boundary_parent, boundary_peer=BOUNDARY_ARMS.get(arm),
          boundary_distill=arm == BOUNDARY_DISTILL_ARM, spectral_supervision=PACKET_SPECTRAL_ARMS.get(arm),
          fixed_dose_structure=FIXED_DOSE_ARMS.get(arm),
          fixed_dose_parent=Path(rt['fixed_dose_parent']).name if arm in FIXED_DOSE_ARMS else None,
          bias_split_mode=bias_mode, bias_mean_recipe=bias_mean,
          fixed_bias_parent=Path(rt['fixed_bias_parent']).name if bias_mode else None,
          dose_refinement_parent=Path(rt['dose_refinement_parent']).name if arm == DOSE_REFINEMENT_ARM else None))


def frozen_transfer(rt, contract):
    root = Path(rt['run_root'])
    arm = rt['r31_native_transfer']
    stamp, smoke = (read(root / name) for name in ('fit.json', 'smoke.json'))
    structure = transfer_structure(arm) is not None
    recorded = arm in RECORDED_ARMS
    cross = NOISE_CROSS_ARMS.get(arm)
    trajectory = arm in TRAJECTORY_ARMS
    views = NOISE_CROSS_VIEWS if cross else RECORDED_VIEWS if recorded else SIGNAL_VIEWS if arm in SIGNAL_ARMS else 2
    response_weight = (.35 if RECORDED_ARMS[arm] else 0.) if recorded else SIGNAL_ARMS.get(arm)
    recorded_pairs = [list(pair) for pair in RECORDED_ARMS[arm]] if recorded else None
    source_scale = scale_settings(arm)
    updates = STEPS * source_scale['step_multiplier'] if source_scale else STEPS
    local_parent = Path(rt['local_direction_parent']).name if arm in LOCAL_ARMS else None
    boundary_parent = Path(rt['boundary_parent_root']).name if arm in BOUNDARY_ARMS or arm in PACKET_SPECTRAL_ARMS else None
    bias_mode = BIAS_SPLIT_ARMS.get(arm)
    bias_mean = bias_mean_recipe(arm)
    two_signals = arm in UNROLL_ARMS or arm in PACKET_SPECTRAL_ARMS or bias_mode is not None
    expected_stages = 4 if arm == DOSE_REFINEMENT_ARM else len(TRAJECTORY_FRACTIONS) if trajectory else 2 if two_signals else 1
    direction_parent = Path(rt['fixed_dose_parent']).name if arm in FIXED_DOSE_ARMS else None
    expected = dict(status='SOURCE_FROZEN', objective=fit_objective(arm),
                    transfer_arm=arm, source_role='U_s',
                    source_contract=contract['protocol'], parent=R31_PAIRED_PRIVATE_RUN,
                    views_per_packet=views,
                    steps=updates, seed=SEED, F_reads=0, TX_reads=0, V_reads=0, target_reads=0)
    if (any(stamp[key] != value for key, value in expected.items()) or (smoke['status'], smoke['transfer_arm']) != ('PASS', arm)
            or smoke.get('structural_gradient', False) != structure
            or stamp.get('source_coverage') != COVERAGE_ARMS.get(arm)
            or smoke.get('source_coverage') != COVERAGE_ARMS.get(arm)
            or stamp.get('signal_response_weight') != response_weight
            or stamp.get('recorded_response_pairs') != recorded_pairs
            or stamp.get('source_scale') != source_scale
            or stamp.get('peer_taps') != PEER_FIT_ARMS.get(arm)
            or stamp.get('noise_cross') != cross
            or smoke.get('noise_cross_probe', False) != bool(cross)
            or stamp.get('trajectory_replay') != TRAJECTORY_ARMS.get(arm)
            or smoke.get('trajectory_replay_probe', False) != trajectory
            or stamp.get('rf_tangent_mode') != RF_TANGENT_ARMS.get(arm)
            or smoke.get('rf_tangent_probe') != RF_TANGENT_ARMS.get(arm)
            or stamp.get('noise_law_mode') != NOISE_LAW_ARMS.get(arm)
            or smoke.get('noise_law_probe') != NOISE_LAW_ARMS.get(arm)
            or stamp.get('wavelet_detail_supervision') != WAVELET_ARMS.get(arm)
            or stamp.get('wavelet_reliability', False) != (arm == WAVELET_RELIABILITY_ARM)
            or smoke.get('wavelet_probe') != (WAVELET_LEVELS if arm in WAVELET_ARMS else None)
            or stamp.get('joint_precision') != JOINT_ARMS.get(arm)
            or smoke.get('joint_precision_probe') != JOINT_ARMS.get(arm)
            or stamp.get('local_direction') != LOCAL_ARMS.get(arm)
            or stamp.get('local_direction_parent') != local_parent
            or smoke.get('local_direction_probe') != LOCAL_ARMS.get(arm)
            or stamp.get('regional_balance') != REGIONAL_ARMS.get(arm)
            or smoke.get('regional_balance_probe') != REGIONAL_ARMS.get(arm)
            or stamp.get('boundary_parent') != boundary_parent
            or stamp.get('boundary_peer') != BOUNDARY_ARMS.get(arm)
            or smoke.get('boundary_peer_probe') != BOUNDARY_ARMS.get(arm)
            or stamp.get('boundary_distill', False) != (arm == BOUNDARY_DISTILL_ARM)
            or smoke.get('boundary_distill_probe', False) != (arm == BOUNDARY_DISTILL_ARM)
            or stamp.get('spectral_supervision') != PACKET_SPECTRAL_ARMS.get(arm)
            or smoke.get('spectral_supervision_probe') != PACKET_SPECTRAL_ARMS.get(arm)
            or stamp.get('fixed_dose_structure') != FIXED_DOSE_ARMS.get(arm)
            or stamp.get('fixed_dose_parent') != direction_parent
            or smoke.get('fixed_dose_structure_probe') != FIXED_DOSE_ARMS.get(arm)
            or stamp.get('bias_split_mode') != bias_mode
            or stamp.get('fixed_bias_parent') != (Path(rt['fixed_bias_parent']).name if bias_mode else None)
            or smoke.get('bias_split_probe') != bias_mode
            or stamp.get('bias_mean_recipe') != bias_mean
            or smoke.get('bias_mean_recipe') != bias_mean
            or stamp.get('dose_refinement_parent') != (Path(rt['dose_refinement_parent']).name
                                                       if arm == DOSE_REFINEMENT_ARM else None)
            or smoke.get('dose_refinement_probe', False) != (arm == DOSE_REFINEMENT_ARM)
            or smoke.get('signal_response_probe', False) != (recorded or arm in SIGNAL_ARMS)
            or smoke.get('unrolled_stages', 1) != expected_stages):
        raise ValueError('Incomplete or incompatible native transfer fit')
    parent = load_parent(rt, contract)
    head = transfer_head(arm)
    head.load_state_dict(torch.load(root / FIT_FILE, map_location=DEVICE, weights_only=True))
    return FrozenNativeTransfer(parent, head).eval().requires_grad_(False)


def frozen_regional_head(rt, contract):
    from .w24_observation_anchor_run import R31_TRANSFER_RUNS

    arm = 'native_regional_direction'
    root = Path(rt['boundary_parent_root'])
    if root.name != R31_TRANSFER_RUNS[arm]:
        raise ValueError('Unexpected regional boundary parent')
    return frozen_transfer(dict(rt, run_root=str(root), r31_native_transfer=arm), contract).head


def frozen_spectral_direction_parent(rt, contract):
    from .w24_observation_anchor_run import R31_TRANSFER_RUNS

    arm = 'native_packet_spectral_noise'
    root = Path(rt['fixed_dose_parent'])
    if root.name != R31_TRANSFER_RUNS[arm]:
        raise ValueError('Unexpected fixed-dose spectral checkpoint')
    return frozen_transfer(dict(rt, run_root=str(root), r31_native_transfer=arm), contract).head
