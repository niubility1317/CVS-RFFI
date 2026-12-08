"""Fit one standalone relative-MAP recipe independently on the two source contracts."""

import argparse
import os
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F

from experiments.pamf_lora_main.independent_relative_map import IndependentRelativeMap, rms
from experiments.pamf_lora_main.independent_relative_map_components import (
    practical_components, source_component_smoke,
)
from experiments.pamf_lora_main import unified_practical_independent_dura_source as archived
from experiments.pamf_lora_main.independent_relative_map_guidance import (
    NATIVE_DELAY_MIN_COHERENCE, NATIVE_DELAY_MIN_SAMPLES, NATIVE_DELAY_REFERENCE, SOURCE_REFERENCES,
    TEACHER_EDIT_RADII, TEACHER_EDIT_STEPS,
    anchor_objective, bounded_edit_target, clean_feature_loss, closest_source_reference, denoising_objective,
    feasible_margin, fingerprint_loss, fingerprint_repair_objective, refinement_objective, teacher_repair_target,
    training_reader,
)
from experiments.pamf_lora_main.shared_practical_urban_run import source_teacher
from experiments.pamf_lora_main.unified_practical_independent_dura import CompactTimeFrequencyCoarse
from experiments.pamf_r46_cuda_graph.graph import GraphCache
from experiments.pamf_restoration.models import complex_iq, pair


RUN = '20261208-phase1-independent-relative-map-lora-wisig-s2026120801-r02'
GUIDED_RUN = '20261208-phase1-independent-relative-map-guided-lora-wisig-s2026120801-r01'
STAGED_RUN = '20261208-phase1-independent-relative-map-anchor-repair-lora-wisig-s2026120801-r01'
WIDE_SOURCE_RUN = '20261208-phase1-independent-relative-map-wide-source-lora-wisig-s2026120801-r01'
COMPONENT_SOURCE_RUN = '20261208-phase1-independent-relative-map-source-components-lora-wisig-s2026120801-r01'
EDIT_SOURCE_RUN = '20261208-phase1-independent-relative-map-projected-edit-lora-wisig-s2026120801-r01'
DENOISE_SOURCE_RUN = '20261208-phase1-independent-relative-map-observed-denoise-lora-wisig-s2026120801-r01'
DENOISE_GAIN_SOURCE_RUN = '20261208-phase1-independent-relative-map-denoise-then-gain-lora-wisig-s2026120801-r01'
FINGERPRINT_SOURCE_RUN = '20261208-phase1-independent-relative-map-feasible-fingerprint-lora-wisig-s2026120801-r01'
CANONICAL_SOURCE_RUN = '20261208-phase1-independent-relative-map-canonical-anchor-lora-wisig-s2026120801-r01'
SOURCE_REFERENCE_RUN = '20261208-phase1-independent-relative-map-source-reference-lora-wisig-s2026120801-r01'
TIMING_REFERENCE_RUN = '20261208-phase1-independent-relative-map-timing-reference-lora-wisig-s2026120801-r01'
FEATURE_REFERENCE_RUN = '20261208-phase1-independent-relative-map-feature-reference-lora-wisig-s2026120801-r01'
TEACHER_REPAIR_RUN = '20261208-phase1-independent-relative-map-teacher-repair-lora-wisig-s2026120801-r01'
WIDE_ANCHOR_RUN = '20261208-phase1-independent-relative-map-wide-anchor-lora-wisig-s2026120801-r01'
WIDE_ANCHOR_WIDTHS = (32, 64, 96, 128)
FEATURE_GUIDED_RUNS = (FEATURE_REFERENCE_RUN, TEACHER_REPAIR_RUN, WIDE_ANCHOR_RUN)
DELAY_REFERENCE_RUNS = (TIMING_REFERENCE_RUN, *FEATURE_GUIDED_RUNS)
SOURCE_REFERENCE_RUNS = (SOURCE_REFERENCE_RUN, *DELAY_REFERENCE_RUNS)
REUSED_ANCHOR_RUNS = (EDIT_SOURCE_RUN, DENOISE_SOURCE_RUN, DENOISE_GAIN_SOURCE_RUN, FINGERPRINT_SOURCE_RUN)
TARGET_REPAIR_RUNS = (
    '20261208-phase1-independent-relative-map-anchor-repair-lora-wisig-s2026120801-r02',
    '20261208-phase1-independent-relative-map-anchor-repair-lora-wisig-s2026120801-r03',
)
MODULE = 'experiments.pamf_lora_main.independent_relative_map_source'
STATUS = 'SOURCE_INDEPENDENT_RELATIVE_MAP'
SEED, STEPS, BATCH, LR = 2026120801, 1800, 8, .00065
L_PER_RX, U_PER_RX = 96, 512
STAGED_L_PER_RX, STAGED_U_PER_RX = 192, 1024
ANCHOR_STEPS, REFINEMENT_STEPS = 3200, 1600
REFINEMENT_LR = .0004
GPUS = {'lora': 3, 'wisig': 7}
WIDE_SOURCE_GPUS = {'lora': 1, 'wisig': 6}
REUSED = ('full', 'other', 'half_strength_merge')
READOUTS = ('relative_map', 'coarse', 'nominal')
MODES = (*REUSED, *READOUTS)
base, stage, route, window = archived.base, archived.stage, archived.route, archived.window
read, write = archived.read, archived.write


def source_recipe(run):
    if run == WIDE_SOURCE_RUN:
        return 2 * STAGED_L_PER_RX, 2 * STAGED_U_PER_RX, True
    if run in (STAGED_RUN, COMPONENT_SOURCE_RUN, CANONICAL_SOURCE_RUN, *SOURCE_REFERENCE_RUNS, *REUSED_ANCHOR_RUNS):
        return STAGED_L_PER_RX, STAGED_U_PER_RX, True
    return L_PER_RX, U_PER_RX, False


def source_gpus(run):
    return WIDE_SOURCE_GPUS if run == WIDE_SOURCE_RUN else GPUS


def source_model(run):
    model = IndependentRelativeMap()
    if run == WIDE_ANCHOR_RUN:
        # Replace the anchor after initialization so shared modules keep the control's initial weights.
        model.coarse = CompactTimeFrequencyCoarse(WIDE_ANCHOR_WIDTHS)
    return model


def spec(runtime):
    rt = read(runtime)
    project, root = Path(rt['project']), Path(rt['run_root'])
    run = rt['run_id']
    allowed = (RUN, GUIDED_RUN, STAGED_RUN, WIDE_SOURCE_RUN, COMPONENT_SOURCE_RUN,
               CANONICAL_SOURCE_RUN, *SOURCE_REFERENCE_RUNS, *REUSED_ANCHOR_RUNS, *TARGET_REPAIR_RUNS)
    if run not in allowed or rt['runner'] != MODULE or root != project/'runs'/run:
        raise ValueError('Expected an unused registered standalone relative-MAP run')
    return rt, project, root


def fit_pools(rt, project, side, *, l_per_rx=L_PER_RX, u_per_rx=U_PER_RX):
    unlabeled, u_ids, spawn = window.source_with_spawn_path(rt, side)
    u_ids = np.asarray(u_ids)
    u_rx = archived.source_receivers(project, side, u_ids)
    if side == 'lora':
        # Resolve the source assets after activating the original LoRa release and reader modules.
        from experiments.pamf_lora_main.full_packet_views import source_contract, source_role

        source_root = archived.lag.parent.gain.validation.lora_source(project)
        contract = source_contract(source_root)
        labeled, _, _, _ = source_role(source_root, contract, 'L_s')
        with np.load(source_root/'L_s_metadata.npz', allow_pickle=False) as meta:
            l_rx = meta['rx_i']
        l_ids = np.arange(len(labeled))
        l_seed_offset = len(unlabeled)
        expected = (0, 1, 2, 3, 4)
    else:
        cache = project/'runs'/archived.WISIG_CACHE/'cache'/'train'
        roles = np.load(cache/'roles.npy', mmap_mode='r', allow_pickle=False)
        l_ids = np.flatnonzero(roles == 'L_s')
        l_rx = np.load(cache/'rx.npy', mmap_mode='r', allow_pickle=False)[l_ids]
        labeled = unlabeled
        l_seed_offset = 0
        expected = (1, 3, 4, 6, 8)
    if any(tuple(np.unique(groups)) != expected for groups in (l_rx, u_rx)):
        raise ValueError('Source L/U must contain the five registered receiver groups')
    rng = np.random.default_rng(SEED + 1)
    u_rows = np.concatenate([rng.choice(u_ids[u_rx == rx], u_per_rx, replace=False) for rx in expected])
    l_rows = np.concatenate([rng.choice(l_ids[l_rx == rx], l_per_rx, replace=False) for rx in expected])
    sim_ids = np.concatenate((u_rows, l_rows + l_seed_offset))
    if len(np.unique(sim_ids)) != len(sim_ids):
        raise ValueError('L and U simulation identities must be disjoint')
    source_io = route.joint.source_io
    packets = np.concatenate((source_io.packet_arrays(unlabeled, u_rows, side),
                              source_io.packet_arrays(labeled, l_rows, side)))
    return packets, sim_ids, (u_rows, l_rows), spawn


def views_for_fit(ids):
    positions = np.random.default_rng(SEED + 2).permutation(len(ids))
    ordinary = positions % 6
    hard = np.where(positions // 6 % 2 == 0, 2, 5)
    return np.stack((ordinary, np.where(ordinary == hard, 7 - hard, hard)))


def make_observations(packets, ids, assignment, side, spawn, *, with_components=False):
    groups = [(v, np.flatnonzero(assignment[v] == n), scene)
              for v in range(len(assignment)) for n, scene in enumerate(stage.VIEWS[1:])
              if np.any(assignment[v] == n)]
    batches = [(packets[rows], ids[rows], scene) for _, rows, scene in groups]
    shape = (len(assignment), *packets.shape)
    received = np.empty(shape, dtype=np.complex64)
    signal = None
    if with_components:
        simulated = window.simulate_batches(batches, side, spawn, simulate=practical_components)
        signal = np.empty_like(received)
        for (v, rows, _), (noisy_part, signal_part) in zip(groups, simulated, strict=True):
            received[v, rows], signal[v, rows] = noisy_part, signal_part
    else:
        simulated = window.simulate_batches(batches, side, spawn)
        for (v, rows, _), noisy_part in zip(groups, simulated, strict=True):
            received[v, rows] = noisy_part
    observed = torch.stack(tuple(route.joint.as_complex(view) for view in received))
    receive_signal = None if signal is None else torch.stack(tuple(route.joint.as_complex(view) for view in signal))
    return observed, receive_signal


def align_to(reference, wave):
    dot = (wave * reference.conj()).mean(-1, keepdim=True)
    rotation = torch.where(dot.abs() > 1.e-8, dot / dot.abs().clamp_min(1.e-8), 1.).detach()
    return wave * rotation.conj()


def mean_energy(x):
    return x.abs().square().mean()


def objective(model, clean, views, rows, *, reader=None, targets=None):
    reference = clean[rows]
    observed = views[:, rows].flatten(0, 1)
    quiet = reference[::4]
    result = model.restore(torch.cat((observed, quiet)))
    noisy_count = len(observed)
    target = reference.repeat(len(views), 1)

    def waveform(wave):
        noisy, preserved = wave.split((noisy_count, len(quiet)))
        aligned = align_to(target, noisy)
        return aligned, mean_energy((aligned - target) / rms(target)), mean_energy(
            (preserved - quiet) / rms(quiet))

    final, fit, keep = waveform(result.restored)
    _, first, first_keep = waveform(result.first)
    _, coarse, coarse_keep = waveform(result.coarse)
    predicted_spectrum = model.gains[0].spectrum(final / rms(target)).abs().log1p()
    target_spectrum = model.gains[0].spectrum(target / rms(target)).abs().log1p()
    spectrum = F.smooth_l1_loss(predicted_spectrum, target_spectrum)
    differences = final.unflatten(0, (len(views), len(reference))) / rms(reference)
    pair_loss = mean_energy(differences[0] - differences[1])

    # Fit the receive action on known source pairs, independent of the tentative recovered waveform.
    physical_target = torch.cat((target, quiet)) / result.scale
    receive_error = (result.observed - result.action(physical_target)).abs().square().mean(-1, keepdim=True)
    noise_fit = F.smooth_l1_loss(result.variance.log(), receive_error.detach().clamp_min(1.e-8).log())
    noisy_shape = fit + .25 * first + .25 * coarse + .5 * spectrum + .05 * pair_loss
    protect = 2. * keep + .4 * first_keep + .4 * coarse_keep
    physical = .1 * receive_error.mean() + .01 * noise_fit
    if reader is None:
        return noisy_shape + protect + physical
    return .25 * noisy_shape + protect + physical + fingerprint_loss(reader, result, targets[rows], len(rows))


@torch.no_grad()
def smoke(model, teacher, packets, side, *, expect_identity=True):
    native = packets if side == 'lora' else pair(packets)
    recovered = model(native)
    if recovered.shape != native.shape or recovered.dtype != native.dtype or not bool(recovered.isfinite().all()):
        raise ValueError('Recovery smoke did not preserve the native IQ interface')
    if expect_identity:
        torch.testing.assert_close(recovered, native, rtol=2.e-5, atol=5.e-6)
    logits = teacher(recovered if side == 'lora' else complex_iq(recovered))
    if logits.shape != (len(packets), 10 if side == 'lora' else 6) or not bool(logits.isfinite().all()):
        raise ValueError('Real frozen reader smoke did not return native finite logits')
    print('INDEPENDENT_RELATIVE_MAP_NO_QUERY_SMOKE', side, 'PASS', flush=True)


def proof(side, commit, run):
    reader_name = {'lora': 'LoRa W24 E104', 'wisig': 'WiSig Tri-SIG-TIME SSL F0'}[side]
    l_per_rx, u_per_rx, staged = source_recipe(run)
    guided = staged or run == GUIDED_RUN
    fit = dict(status=f'{STATUS}_WEIGHTS_FROZEN', dataset=side, code_commit=commit, steps=STEPS,
               seed=SEED, batch=BATCH, source_roles=['L_s', 'U_s'], source_tx_reads=0,
               source_v_reads=0, target_reads=0, restoration_ancestors=[],
               training_readers=[reader_name] if guided else [],
               l_packets=5*l_per_rx, u_packets=5*u_per_rx)
    if staged:
        fit.update(steps=ANCHOR_STEPS + REFINEMENT_STEPS, anchor_steps=ANCHOR_STEPS,
                   refinement_steps=REFINEMENT_STEPS, repair_against_frozen_anchor=True)
    if run == COMPONENT_SOURCE_RUN:
        fit['source_signal_and_added_noise_supervision'] = True
    if run in REUSED_ANCHOR_RUNS:
        fit.update(restoration_ancestors=[STAGED_RUN], source_anchor_side=side,
                   new_training_steps=REFINEMENT_STEPS, projected_source_edit_supervision=True)
    if run in (DENOISE_SOURCE_RUN, DENOISE_GAIN_SOURCE_RUN, FINGERPRINT_SOURCE_RUN):
        fit['projected_edit_target'] = 'observed_additive_noise'
    if run == DENOISE_GAIN_SOURCE_RUN:
        fit.update(steps=ANCHOR_STEPS + 2 * REFINEMENT_STEPS, refinement_steps=2 * REFINEMENT_STEPS,
                   new_training_steps=2 * REFINEMENT_STEPS, temporal_denoising_steps=REFINEMENT_STEPS,
                   identity_gain_steps=REFINEMENT_STEPS)
    if run == FINGERPRINT_SOURCE_RUN:
        fit.update(steps=ANCHOR_STEPS + 3 * REFINEMENT_STEPS, refinement_steps=3 * REFINEMENT_STEPS,
                   restoration_ancestors=[STAGED_RUN, DENOISE_GAIN_SOURCE_RUN],
                   feasible_fingerprint_steps=REFINEMENT_STEPS, fingerprint_gradient_cap_relative_to_waveform=.5)
    if run in (CANONICAL_SOURCE_RUN, *SOURCE_REFERENCE_RUNS):
        fit.update(steps=ANCHOR_STEPS + 2 * REFINEMENT_STEPS, refinement_steps=2 * REFINEMENT_STEPS,
                   new_training_steps=ANCHOR_STEPS + 2 * REFINEMENT_STEPS, temporal_denoising_steps=REFINEMENT_STEPS,
                   identity_gain_steps=REFINEMENT_STEPS, anchor_fingerprint_gradient_cap_relative_to_waveform=.5)
        if run == CANONICAL_SOURCE_RUN:
            fit.update(native_clean_anchor=True, projected_edit_target='native_clean_iq')
        else:
            fit.update(training_references=list(SOURCE_REFERENCES), minimum_edit_reference=True,
                       projected_edit_target='teacher_supported_source_iq')
            if run in DELAY_REFERENCE_RUNS:
                fit['training_references'].append(NATIVE_DELAY_REFERENCE)
                fit.update(native_delay_min_samples=NATIVE_DELAY_MIN_SAMPLES,
                           native_delay_min_coherence=NATIVE_DELAY_MIN_COHERENCE)
    if run in FEATURE_GUIDED_RUNS:
        fit.update(clean_teacher_feature_cosine_weight=1., temporal_fingerprint_gradient_cap_relative_to_waveform=.5)
    if run == WIDE_ANCHOR_RUN:
        fit['anchor_widths'] = list(WIDE_ANCHOR_WIDTHS)
    if run == TEACHER_REPAIR_RUN:
        fit.update(restoration_ancestors=[FEATURE_REFERENCE_RUN], source_anchor_side=side,
                   new_training_steps=2 * REFINEMENT_STEPS, projected_edit_target='verified_teacher_repair_or_source_iq',
                   teacher_repair_steps=TEACHER_EDIT_STEPS, teacher_repair_radii=list(TEACHER_EDIT_RADII))
    return fit


def load_own_source_initialization(model, project, side, u_rows, l_rows, sim_ids, views, *, full=False, parent_run=None):
    if parent_run is None:
        parent_run = DENOISE_GAIN_SOURCE_RUN if full else STAGED_RUN
    parent = project/'runs'/parent_run/side
    runtime = read(project/'releases'/(parent_run+'-release')/'runtime.json')
    fit = read(parent/'fit.json')
    expected = proof(side, runtime['code_commit'], parent_run)
    if runtime['run_id'] != parent_run or any(fit.get(k) != v for k, v in expected.items()):
        raise ValueError('Expected the registered same-domain initialization fit')
    selection = dict(u_rows=u_rows, l_rows=l_rows, sim_ids=sim_ids, views=views)
    with np.load(parent/'source-selection.npz', allow_pickle=False) as original:
        if any(not np.array_equal(original[k], v) for k, v in selection.items()):
            raise ValueError('Anchor source physical IDs or simulated views differ')
    checkpoint = torch.load(parent/'model.pt', map_location='cpu', weights_only=True)
    if checkpoint['proof'] != fit:
        raise ValueError('Anchor checkpoint and fit evidence differ')
    if full:
        model.load_state_dict(checkpoint['state_dict'], strict=True)
        print('INDEPENDENT_RELATIVE_MAP_OWN_SPLIT_FIT_MATCH', side, 'PASS', flush=True)
    else:
        anchor = torch.nn.ModuleDict(dict(coarse=model.coarse, estimator=model.estimator))
        initial = {k: v for k, v in checkpoint['state_dict'].items()
                   if k.startswith(('coarse.', 'estimator.'))}
        anchor.load_state_dict(initial, strict=True)
        print('INDEPENDENT_RELATIVE_MAP_OWN_ANCHOR_MATCH', side, 'PASS', flush=True)


def train_staged(model, reader, clean, received, targets, side, *, receive_signal=None,
                 supervise_edit=False, denoise_then_gain=False, canonical=False, source_reference=None,
                 feature_reader=None, clean_features=None, repairs=None):
    selected = source_reference is not None
    if denoise_then_gain and (receive_signal is None or not (supervise_edit or canonical or selected)):
        raise ValueError('Separated training requires a registered anchor plan and matched source noise traces')
    train = route.joint.optimizer.train_steps
    guidance_reader = feature_reader if feature_reader is not None else reader
    anchor = torch.nn.ModuleList((model.coarse, model.estimator))
    anchor_label = 'relative-map-anchor'
    waveform_label = 'relative-map-observed-waveform'
    if selected:
        anchor_label = 'relative-map-minimum-edit-anchor'
        waveform_label = 'relative-map-minimum-edit-waveform'
    elif canonical:
        anchor_label = 'relative-map-canonical-anchor'
        waveform_label = 'relative-map-canonical-waveform'
    if repairs is not None:
        waveform_label = 'relative-map-teacher-repair-waveform'
    if not supervise_edit:
        anchor_parameters = tuple(anchor.parameters()) if canonical or selected else None
        train(anchor, lambda rows: anchor_objective(
            model, guidance_reader, clean, received, targets, rows, receive_signal=receive_signal,
            canonical_parameters=anchor_parameters, source_reference=source_reference, clean_features=clean_features),
              clean.device, size=len(clean), batch=BATCH, steps=ANCHOR_STEPS, seed=SEED+3, lr=LR,
              label=anchor_label, dataset=side)
    anchor.eval().requires_grad_(False)
    refiners = torch.nn.ModuleList((model.priors, model.gains))
    label = 'relative-map-anchor-repair'
    if denoise_then_gain:
        model.gains.requires_grad_(False)
        prior_parameters = tuple(model.priors.parameters()) if clean_features is not None else None
        train(model.priors, lambda rows: denoising_objective(model, clean, received, receive_signal, rows,
                                                            canonical=canonical, source_reference=source_reference,
                                                            reader=feature_reader, clean_features=clean_features,
                                                            parameters=prior_parameters, repairs=repairs),
              clean.device, size=len(clean), batch=BATCH, steps=REFINEMENT_STEPS, seed=SEED+4, lr=REFINEMENT_LR,
              label=waveform_label, dataset=side)
        model.priors.eval().requires_grad_(False)
        model.gains.requires_grad_(True)
        refiners, label = model.gains, 'relative-map-real-gain'
        supervise_edit = False

    def score_anchor(chunk):
        if denoise_then_gain:
            return reader(model.restore(chunk).restored)
        return reader(complex_iq(model.coarse(pair(chunk / rms(chunk)))[0]) * rms(chunk))

    with torch.no_grad():
        anchors = torch.stack(tuple(torch.cat([
            score_anchor(chunk) for chunk in views.split(stage.BATCH[side])
        ]) for views in received))
    train(refiners, lambda rows: refinement_objective(
        model, guidance_reader, clean, received, targets, anchors, rows, supervise_edit=supervise_edit,
        receive_signal=receive_signal if supervise_edit else None, clean_features=clean_features,
        source_reference=source_reference, repairs=repairs),
          clean.device, size=len(clean), batch=BATCH, steps=REFINEMENT_STEPS, seed=SEED+4, lr=REFINEMENT_LR,
          label=label, dataset=side)


def train_fingerprint_repair(model, reader, clean, received, receive_signal, targets, side):
    model.eval().requires_grad_(False)
    labels = targets.argmax(-1)
    quiet_floors = feasible_margin(labels, targets.clamp_min(1.e-8).log())
    batch = stage.BATCH[side]
    floors = []
    with torch.no_grad():
        for view, noiseless in zip(received, receive_signal, strict=True):
            current = []
            for raw, source, label in zip(view.split(batch), noiseless.split(batch), labels.split(batch), strict=True):
                output = model.restore(raw)
                oracle = bounded_edit_target(output.coarse, source - raw)
                scores = reader(torch.cat((output.coarse, output.restored, oracle))).split(len(raw))
                current.append(feasible_margin(label, *scores))
            floors.append(torch.cat(current))
    floors = torch.stack(floors)
    model.priors.train().requires_grad_(True)
    parameters = tuple(model.priors.parameters())
    route.joint.optimizer.train_steps(model.priors, lambda rows: fingerprint_repair_objective(
        model, reader, clean, received, receive_signal, labels, floors, quiet_floors, rows, parameters),
        clean.device, size=len(clean), batch=BATCH, steps=REFINEMENT_STEPS, seed=SEED+5, lr=REFINEMENT_LR,
        label='relative-map-feasible-fingerprint', dataset=side)


@torch.no_grad()
def select_training_references(reader, clean, received, signal, targets, batch, *, resolve_delay=False):
    reference = torch.empty_like(received)
    counts = []
    names = (*SOURCE_REFERENCES, NATIVE_DELAY_REFERENCE) if resolve_delay else SOURCE_REFERENCES
    for dst, raw, noiseless in zip(reference, received, signal, strict=True):
        totals = torch.zeros(len(names), dtype=torch.long, device=clean.device)
        for start in range(0, len(clean), batch):
            rows = slice(start, start + batch)
            dst[rows], choice = closest_source_reference(
                reader, clean[rows], raw[rows], noiseless[rows], targets[rows], resolve_delay=resolve_delay)
            totals += torch.bincount(choice, minlength=len(names))
        counts.append(dict(zip(names, totals.tolist(), strict=True)))
    return reference, counts


@torch.no_grad()
def add_teacher_repair_references(model, reader, received, targets, reference):
    repairs = torch.zeros(received.shape[:2], dtype=torch.bool, device=received.device)
    for raw, dst, accepted in zip(received, reference, repairs, strict=True):
        for start in range(0, len(raw), BATCH):
            rows = slice(start, start + BATCH)
            _, _, scale, coarse, _, _, _ = model.prepare(raw[rows])
            dst[rows], accepted[rows] = teacher_repair_target(
                reader, complex_iq(coarse) * scale, scale, targets[rows], dst[rows],
            )
    return repairs


def worker(runtime, side):
    rt, project, root = spec(runtime)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != str(source_gpus(rt['run_id'])[side]):
        raise ValueError('Worker GPU differs from preregistration')
    base.numerical_policy()
    torch.manual_seed(SEED)
    start = monotonic()
    l_per_rx, u_per_rx, staged = source_recipe(rt['run_id'])
    packets, ids, (u_rows, l_rows), spawn = fit_pools(rt, project, side, l_per_rx=l_per_rx, u_per_rx=u_per_rx)
    canonical = rt['run_id'] == CANONICAL_SOURCE_RUN
    select_reference = rt['run_id'] in SOURCE_REFERENCE_RUNS
    denoise_then_gain = rt['run_id'] in (DENOISE_GAIN_SOURCE_RUN, CANONICAL_SOURCE_RUN, *SOURCE_REFERENCE_RUNS)
    repair_fingerprints = rt['run_id'] == FINGERPRINT_SOURCE_RUN
    teacher_repairs = rt['run_id'] == TEACHER_REPAIR_RUN
    with_components = rt['run_id'] in (COMPONENT_SOURCE_RUN, DENOISE_SOURCE_RUN, DENOISE_GAIN_SOURCE_RUN,
                                      FINGERPRINT_SOURCE_RUN, CANONICAL_SOURCE_RUN, *SOURCE_REFERENCE_RUNS)
    supervise_edit = teacher_repairs or rt['run_id'] in REUSED_ANCHOR_RUNS
    clean = route.joint.source_io.unit_iq(packets)
    model = source_model(rt['run_id']).cuda()
    guided = staged or rt['run_id'] == GUIDED_RUN
    feature_reader = None
    if rt['run_id'] in FEATURE_GUIDED_RUNS:
        feature_reader = training_reader(rt, side, return_features=True)

        def reader(waves):
            return feature_reader(waves)[0]
    else:
        reader = training_reader(rt, side) if guided else source_teacher(rt, side, differentiable=False)
    assignment = views_for_fit(ids)
    if repair_fingerprints:
        load_own_source_initialization(model, project, side, u_rows, l_rows, ids, assignment, full=True)
    if teacher_repairs:
        load_own_source_initialization(model, project, side, u_rows, l_rows, ids, assignment,
                                       parent_run=FEATURE_REFERENCE_RUN)
        model.eval()
    smoke(model, reader, clean[:2], side, expect_identity=not (repair_fingerprints or teacher_repairs))
    if guided:
        with torch.no_grad():
            target = reader(clean[:2]).softmax(-1)
        probe = torch.cat((clean[:2].roll(1, -1), clean[:2].roll(-1, -1), clean[:1]))
        probe.requires_grad_(True)
        gradient, = torch.autograd.grad(fingerprint_loss(reader, model.restore(probe), target, 2), probe)
        if not bool(gradient.isfinite().all() & (gradient.abs().sum() > 0.)):
            raise FloatingPointError('The same-domain classifier must provide a finite IQ gradient')
        print('INDEPENDENT_RELATIVE_MAP_FINGERPRINT_GRADIENT', side, 'PASS', flush=True)
        if feature_reader is not None:
            with torch.no_grad():
                _, reference_features = feature_reader(clean[:2])
            _, probe_features = feature_reader(model.restore(probe).restored)
            gradient, = torch.autograd.grad(clean_feature_loss(probe_features, reference_features), probe)
            if not bool(gradient.isfinite().all() & (gradient.abs().sum() > 0.)):
                raise FloatingPointError('The same-domain Clean embedding must provide a finite IQ gradient')
            print('INDEPENDENT_RELATIVE_MAP_CLEAN_FEATURE_GRADIENT', side, reference_features.shape[-1], 'PASS', flush=True)
            del reference_features, probe_features
    if with_components:
        source_component_smoke(packets[:2], ids[:2], side)
        print('INDEPENDENT_RELATIVE_MAP_SOURCE_COMPONENT_SMOKE', side, 'PASS', flush=True)
    if supervise_edit and not (repair_fingerprints or teacher_repairs):
        load_own_source_initialization(model, project, side, u_rows, l_rows, ids, assignment)
    folder = root/side
    with (folder/'source-selection.npz').open('xb') as stream:
        np.savez(stream, u_rows=u_rows, l_rows=l_rows, sim_ids=ids, views=assignment)
    received, receive_signal = make_observations(
        packets, ids, assignment, side, spawn, with_components=with_components,
    )
    targets = source_reference = clean_features = repairs = None
    if guided:
        with torch.no_grad():
            batches = clean.split(stage.BATCH[side])
            if feature_reader is None:
                targets = torch.cat([reader(waves).softmax(-1) for waves in batches])
            else:
                logits, features = zip(*(feature_reader(waves) for waves in batches), strict=True)
                targets = torch.cat(logits).softmax(-1)
                clean_features = torch.cat(features)
                del logits, features
            del batches
    if select_reference:
        source_reference, counts = select_training_references(
            reader, clean, received, receive_signal, targets, stage.BATCH[side],
            resolve_delay=rt['run_id'] in DELAY_REFERENCE_RUNS,
        )
        write(folder/'reference-selection.json', dict(dataset=side, packets=len(clean), by_view=counts))
        print('INDEPENDENT_RELATIVE_MAP_SOURCE_REFERENCES_READY', side, counts, flush=True)
    if teacher_repairs:
        repairs = add_teacher_repair_references(model, reader, received, targets, source_reference)
        accepted = repairs.sum(dim=1).tolist()
        write(folder/'teacher-repair-counts.json', dict(dataset=side, packets=len(clean), accepted_by_view=accepted))
        print('INDEPENDENT_RELATIVE_MAP_SOURCE_TEACHER_REPAIRS_READY', side, accepted, flush=True)
    torch.cuda.synchronize()
    prepared = monotonic() - start
    if repair_fingerprints:
        train_fingerprint_repair(model, reader, clean, received, receive_signal, targets, side)
    elif staged:
        train_staged(model, reader, clean, received, targets, side,
                    receive_signal=receive_signal, supervise_edit=supervise_edit, denoise_then_gain=denoise_then_gain,
                    canonical=canonical, source_reference=source_reference,
                    feature_reader=feature_reader, clean_features=clean_features, repairs=repairs)
    else:
        route.joint.optimizer.train_steps(
            model, lambda rows: objective(model, clean, received, rows,
                                         reader=reader if guided else None, targets=targets), clean.device,
            size=len(ids), batch=BATCH, steps=STEPS, seed=SEED+3, lr=LR,
            label='standalone-relative-map', dataset=side,
        )
    torch.cuda.synchronize()
    frozen = dict(proof(side, rt['code_commit'], rt['run_id']), native_smoke=True,
                  parameters=sum(p.numel() for p in model.parameters()),
                  preparation_seconds=prepared, training_seconds=monotonic()-start-prepared,
                  peak_cuda_bytes=torch.cuda.max_memory_allocated())
    model.eval().requires_grad_(False)
    with (folder/'model.pt').open('xb') as stream:
        torch.save(dict(proof=frozen, state_dict=model.state_dict()), stream)
    write(folder/'fit.json', frozen)
    del packets, clean, received, receive_signal, targets, source_reference, reader, feature_reader, clean_features, repairs

    def readouts(raw):
        ctx = model.prepare(raw)
        output = model.refine(ctx)
        return output.restored, output.coarse, model.refine(ctx, relative=False).restored

    reader = source_teacher(rt, side, differentiable=False)
    graph = GraphCache(readouts, validator=archived.validate_complex)
    controls = archived.previous.combined_controls(project, side)
    archived_control_cols = [archived.previous.REUSED.index(key) for key in REUSED]
    ids, rx, days, predictions, errors = controls
    base.predict_cached(rt, project, folder, side, SimpleNamespace(readouts=lambda raw, *_: graph(raw)),
        reader, (ids, rx, days, predictions[:, archived_control_cols], errors[:, archived_control_cols]),
        REUSED, READOUTS, reference_run=archived.previous.previous.RUN, case_log='INDEPENDENT_RELATIVE_MAP_CASE')


def frozen(root, side, commit):
    fit = read(root/side/'fit.json')
    expected = proof(side, commit, root.name)
    if any(fit.get(k) != v for k, v in expected.items()):
        raise ValueError('Expected the complete, source-only relative MAP fit')
    return stage.matched.frozen(root, side, commit, modes=MODES, steps=expected['steps'],
                                cases=stage.VIEWS, count=stage.COUNT)


def score(runtime):
    rt, project, root = spec(runtime)
    base.write_scores(rt, project, root, STATUS, frozen, MODES, READOUTS, REUSED)


def dispatch(runtime):
    rt, project, root = spec(runtime)
    if rt['run_id'] in TARGET_REPAIR_RUNS:
        from experiments.pamf_lora_main import independent_relative_map_formal as formal

        return formal.repair_lora(runtime, rt, project, root, MODULE, GPUS['lora'], STAGED_RUN)
    base.dispatch_run(runtime, spec, rt['run_id'], MODULE, STATUS, frozen, READOUTS, gpus=source_gpus(rt['run_id']))
    if rt['run_id'] == STAGED_RUN:
        from experiments.pamf_lora_main import independent_relative_map_formal as formal

        formal.dispatch(runtime, rt, root, MODULE, GPUS, STATUS)


def target(runtime, side):
    from experiments.pamf_lora_main import independent_relative_map_formal as formal

    formal.predict(runtime, side)


def score_target_wisig(runtime):
    from experiments.pamf_lora_main import independent_relative_map_formal as formal

    rt, project, root = spec(runtime)
    training_run = STAGED_RUN if rt['run_id'] in TARGET_REPAIR_RUNS else rt['run_id']
    formal.require_target_freeze(root, training_run=training_run)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('Independent target truth scorer must be CPU-only')
    formal.archive_paths(project)
    from experiments.pamf_lora_main.dura_real_gain_formal_score import score_wisig

    score_wisig(project, root / 'wisig-target-scores.json', candidate_run=f'{root.name}/formal/wisig')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    for command in ('dispatch', 'worker', 'score', 'target', 'score-target-wisig'):
        action = sub.add_parser(command)
        action.add_argument('runtime', type=Path)
        if command in ('worker', 'target'):
            action.add_argument('side', choices=tuple(GPUS))
    args = parser.parse_args()
    {'dispatch': dispatch, 'worker': worker, 'score': score, 'target': target,
     'score-target-wisig': score_target_wisig}[args.command](
        args.runtime, *([args.side] if args.command in ('worker', 'target') else []))


if __name__ == '__main__':
    main()
