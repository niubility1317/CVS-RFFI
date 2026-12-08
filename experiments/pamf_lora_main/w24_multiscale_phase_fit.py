"""Fit full-band phase residuals on two source noise views per packet."""

from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from zlib import crc32

import numpy as np
import torch

from experiments.cric_dura_comparison.io import read, write

from .full_packet_views import source_role
from .w24_factor_audit import trace_components
from .w24_multiscale_phase import MultiscalePhaseResidual, cap_chirp_edit
from .w24_observation_anchor_run import (
    BATCH, DEVICE, DURA_RUN, EDGE, FIRST_NOISY_UPDATE, SEED, SIGNATURE_PHASE_RUN, TRAIN_NAMESPACE, VIEWS, WIENER_SHAPE_RUN,
    as_iq, bind_redraw_simulator, components, dura_model, exact_shape_parent, source_contract,
    source_tools, update_budget, variants,
)
from .w24_observation_exact_fit import PER_RX_VIEW, PRIVATE_PANEL_SEED, batch_views, exact_panels
from .w24_observation_private_fit import independent_views
from .w24_observation_residual import CHIRP_POINTS, observation_context, offband_power, split_local_quadrature
from .w24_source_signature import (
    SIGNATURE_BATCH, SIGNATURE_STEPS, SourceSignature, pair_loss, signature_alignment, signature_geometry,
)


NOISE_AMPLITUDES = (.45, .65, .82, 1.)
LAGS = (1, 4, 16)
METRICS = ('parent_phase_error', 'restored_phase_error', 'phase_direction_cosine',
           'learned_phase_power', 'exact_phase_power', 'chirp_gain_leakage', 'measurement_error', 'restored_error')
COMPLEX_METRICS = ('parent_complex_error', 'restored_complex_error', 'complex_direction_cosine',
                   'learned_complex_power', 'exact_capped_complex_power', *METRICS[5:],
                   'radial_direction_cosine', 'quadrature_direction_cosine')
SIGNATURE_METRICS = ('parent_signature_error', 'restored_signature_error', 'matched_signature_similarity',
                     'other_packet_signature_similarity')
SIGNATURE_NOISE_DOSE = .55


def training_views(scene, packet):
    primary, second, exact = independent_views(scene, packet)
    return primary, (exact + student_noise_amplitude(packet[0]) * (second - exact)).astype(second.dtype, copy=False), exact


def student_noise_amplitude(identity):
    return NOISE_AMPLITUDES[crc32(str(identity).encode('utf-8')) % len(NOISE_AMPLITUDES)]


def channel_peer(scene, packet, realization, *, dose):
    identity, receiver, waveform = packet
    observed, quiet, _ = trace_components(
        waveform, scene, receiver, identity, TRAIN_NAMESPACE, realization=realization,
    )
    noisy = quiet + dose * student_noise_amplitude(identity) * (observed - quiet)
    return noisy.astype(np.complex64), quiet.astype(np.complex64)


def signature_peer(scene, packet, realization):
    return channel_peer(scene, packet, realization, dose=SIGNATURE_NOISE_DOSE)


def recovery_views(scene, packet, *, cross_channel, realization='recovery-train-peer'):
    if cross_channel and scene != 'clean':
        raw, exact = components(TRAIN_NAMESPACE, scene, packet)
        peer, peer_exact = channel_peer(scene, packet, realization, dose=1.)
        return raw, peer, exact, peer_exact
    raw, peer, exact = training_views(scene, packet)
    return raw, peer, exact, exact


def recovery_peer_holdout_views(scene, packet):
    peer, exact = channel_peer(scene, packet, 'recovery-holdout-peer', dose=1.)
    # The waveform-only holdout uses just the first view and its reference.
    return peer, peer, exact


def signature_original_rows(width):
    # Exact-fit expansion interleaves the original and additional rows within each receiver.
    return np.arange(width).reshape(-1, 2 * PER_RX_VIEW)[:, :PER_RX_VIEW].ravel()


@torch.no_grad()
def phase_examples(head, dura, raw, exact):
    scale, observed, *_, predicted = observation_context(dura, raw)
    removed, variance = head.parent_terms(observed, predicted)
    return observed, predicted, removed, variance, exact / scale


def phase_update(head, examples):
    observed, predicted, removed, variance, exact = examples
    measured = observed - removed
    target = head.project_edit(measured - exact, measured)
    if head.complex_shape:
        target = cap_chirp_edit(target, removed)
    estimate = head.removed_delta(observed, predicted, removed, variance)
    return measured, estimate, target


def center_window(frontend, waveform):
    return frontend.aperture(waveform)[..., :-2 * EDGE]


def phase_increment_error(measured, restored, oracle):
    def unit(x):
        return x / x.abs().clamp_min(.03)

    base, candidate, target = map(unit, (measured, restored, oracle))

    def pattern(x, lag):
        return x[..., lag:] * x[..., :-lag].conj()

    errors = []
    for lag in LAGS:
        wanted = pattern(target, lag)
        before, after = (pattern(x, lag) - wanted for x in (base, candidate))
        weight = (oracle[..., lag:].abs() * oracle[..., :-lag].abs()).sqrt().clamp_max(2)
        b, a = ((weight * error.abs().square()).mean((-2, -1)) for error in (before, after))
        errors.append(a / (b + .005))
    return torch.stack(errors).mean()


def balanced_complex_error(estimate, target, measured):
    predicted = split_local_quadrature(estimate, measured)
    expected = split_local_quadrature(target, measured)
    losses = []
    for a, b in zip(predicted, expected, strict=True):
        err = (a - b).unflatten(-1, (-1, CHIRP_POINTS)).abs().square().mean(-1)
        power = b.unflatten(-1, (-1, CHIRP_POINTS)).abs().square().mean(-1)
        losses.append(err / (power + 1e-4))
    return .5 * (losses[0].mean(-1) + losses[1].mean(-1))


def loss(head, frontend, examples, signature=None, *, distill=False):
    measured, edit, desired = phase_update(head, examples)
    if head.complex_shape:
        native_error = balanced_complex_error(edit, desired, measured)
    else:
        native_target = desired.abs().square().mean(-1)
        native_error = (edit - desired).abs().square().mean(-1) / (native_target + 1e-4)
    baseline, proposed, oracle = (center_window(frontend, x) for x in (measured, measured - edit, measured - desired))
    target_power = (baseline - oracle).abs().square().mean((-2, -1))
    visible = (proposed - oracle).abs().square().mean((-2, -1)) / (target_power + 1e-5)
    increments = phase_increment_error(baseline, proposed, oracle)
    physical = .25 * native_error.mean() + .55 * visible.mean() + .20 * increments
    if signature is None:
        return physical
    align = signature_geometry if distill else signature_alignment
    return .55 * physical + .45 * align(signature, proposed, oracle)


def pretrain_signature(root, frontend, pools, width, peers=None):
    """Use the original fit subset and leave comparison holdouts untouched."""
    torch.manual_seed(SEED + 25)
    signature = SourceSignature().to(DEVICE)
    optimizer = torch.optim.AdamW(signature.parameters(), lr=3e-4, weight_decay=1e-4)
    rng = np.random.default_rng(PRIVATE_PANEL_SEED + 25)
    original = signature_original_rows(width)
    for step in range(1, SIGNATURE_STEPS + 1):
        scene = 1 + (step - 1) % (len(VIEWS) - 1)
        selected = rng.choice(original, SIGNATURE_BATCH, replace=False) + width * scene
        indices = torch.tensor(selected.tolist(), dtype=torch.long)
        raw_a, quiet_a = (pools[0][i][indices].to(DEVICE) for i in (0, -1))
        raw_b, quiet_b = (pools[1][i][indices].to(DEVICE) for i in (0, -1))
        clean = signature(center_window(frontend, quiet_a))
        a = signature(center_window(frontend, quiet_a + SIGNATURE_NOISE_DOSE * (raw_a - quiet_a)))
        if peers is None:
            peer = center_window(frontend, quiet_b + SIGNATURE_NOISE_DOSE * (raw_b - quiet_b))
        else:
            peer_indices = torch.tensor(np.searchsorted(original, selected - width * scene).tolist(), dtype=torch.long)
            peer = peers[scene][peer_indices].to(DEVICE)
        b = signature(peer)
        objective = .5 * (pair_loss(a, clean) + pair_loss(b, clean))
        optimizer.zero_grad(set_to_none=True)
        objective.backward()
        torch.nn.utils.clip_grad_norm_(signature.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        if step == 1 or step % 384 == 0:
            print('OBSERVATION_SOURCE_SIGNATURE_UPDATE', step, float(objective.detach()), flush=True)
    with (root / 'source-signature.pt').open('xb') as stream:
        torch.save(signature.state_dict(), stream)
    return signature.eval().requires_grad_(False)


def load_signature(root, contract):
    record = read(root / 'fit.json')
    smoke = read(root / 'smoke.json')
    if (root.name != SIGNATURE_PHASE_RUN or smoke['status'] != 'PASS' or smoke['source_role'] != 'U_s'
            or (record['status'], record['signature_phase'], record['source_contract'], record['source_role'],
                record['signature_steps'], record['seed'], record['exact_shape_parent'])
            != ('SOURCE_FROZEN', True, contract['protocol'], 'U_s', SIGNATURE_STEPS, SEED, WIENER_SHAPE_RUN)
            or any(record[key] for key in ('F_reads', 'TX_reads', 'V_reads', 'target_reads'))):
        raise ValueError('The signature must be the frozen source-U encoder from R68')
    signature = SourceSignature().to(DEVICE)
    signature.load_state_dict(torch.load(root / 'source-signature.pt', map_location=DEVICE, weights_only=True))
    return signature.eval().requires_grad_(False)


@torch.no_grad()
def signature_peer_cache(data, ids, rx, panels, frontend, workers):
    original = signature_original_rows(panels.shape[1])
    result = {}
    for index, scene in enumerate(VIEWS[1:], 1):
        batches = batch_views(
            data, ids, rx, panels[index, original], scene, workers,
            view_builder=lambda name, packet: signature_peer(name, packet, 'signature-train-peer'),
        )
        result[index] = torch.cat([center_window(frontend, peer).cpu() for peer, _ in batches])
        print('OBSERVATION_SIGNATURE_CHANNEL_CACHE', scene, len(result[index]), flush=True)
    return result


def signature_retrieval(first, second, same_receiver):
    similarities = first @ second.T
    positives = similarities.diagonal()
    different_packets = ~torch.eye(len(first), dtype=torch.bool, device=first.device)
    negatives = similarities[same_receiver & different_packets]
    allowed = similarities.masked_fill(~same_receiver, -torch.inf)
    rows = torch.arange(len(first), device=first.device)
    top1 = .5 * ((allowed.argmax(-1) == rows).float().mean() + (allowed.argmax(0) == rows).float().mean())
    return dict(same_packet_cosine=float(positives.mean()), same_receiver_other_packet_cosine=float(negatives.mean()),
                same_receiver_top1=float(top1))


@torch.no_grad()
def signature_channel_holdout(data, ids, rx, excluded, frontend, workers, current, baseline):
    receivers = rx[excluded]
    same_receiver = torch.tensor((receivers[:, None] == receivers).tolist(), dtype=torch.bool, device=DEVICE)
    by_scene = {}

    def held_views(name, packet):
        raw, other, exact = training_views(name, packet)
        peer, _ = signature_peer(name, packet, 'signature-holdout-peer')
        return (exact + SIGNATURE_NOISE_DOSE * (raw - exact),
                exact + SIGNATURE_NOISE_DOSE * (other - exact), peer)

    for scene in VIEWS[1:]:
        views = batch_views(data, ids, rx, excluded, scene, workers, view_builder=held_views)
        windows = [tuple(center_window(frontend, iq) for iq in batch) for batch in views]
        primary, redraw, independent = (torch.cat(column) for column in zip(*windows, strict=True))
        by_scene[scene] = {}
        for name, encoder in (('R68', baseline), ('cross_channel', current)):
            a, b, peer = map(encoder, (primary, redraw, independent))
            by_scene[scene][name] = dict(same_channel=signature_retrieval(a, b, same_receiver),
                                        cross_channel=signature_retrieval(a, peer, same_receiver))
    return dict(source_role='U_s', target_reads=0, n=len(excluded), by_scene=by_scene)


def direction_cosine(proposed, desired, proposed_power, desired_power):
    overlap = (proposed.conj() * desired).real.mean(-1)
    return (overlap / (proposed_power * desired_power).sqrt().clamp_min(1e-12)).clamp(-1, 1)


def holdout_metrics(head, signature=None):
    base = COMPLEX_METRICS if head.complex_shape else METRICS
    return (*base, *SIGNATURE_METRICS) if signature is not None else base


@torch.no_grad()
def holdout(head, dura, threshold, frontend, views, signature=None):
    rows = []
    for raw, other, exact in views:
        example = phase_examples(head, dura, raw, exact)
        baseline, proposed, desired = phase_update(head, example)
        active = (offband_power(example[0]) > threshold)[:, None]
        baseline = torch.where(active, baseline, example[0])
        proposed, desired = (torch.where(active, edit, 0.) for edit in (proposed, desired))
        x, y = (t.abs().square().mean(-1) for t in (proposed, desired))
        cosine = direction_cosine(proposed, desired, x, y)
        gain = (proposed * baseline.conj()).unflatten(-1, (8, -1)).mean(-1).abs().square().mean(-1)
        wave_errors = [center_window(frontend, wave).abs().square().mean((-2, -1))
                       for wave in (desired, desired - proposed, baseline - example[-1], baseline - proposed - example[-1])]
        values = (*wave_errors[:2], cosine, x, y, gain, *wave_errors[2:])
        if head.complex_shape:
            pred_parts = split_local_quadrature(proposed, baseline)
            exact_parts = split_local_quadrature(desired, baseline)
            values += tuple(direction_cosine(a, b, a.abs().square().mean(-1), b.abs().square().mean(-1))
                            for a, b in zip(pred_parts, exact_parts, strict=True))
        if signature is not None:
            base, result, oracle = (signature(center_window(frontend, z))
                                    for z in (baseline, baseline - proposed, baseline - desired))
            base_error = 1 - (base * oracle).sum(-1)
            result_error = 1 - (result * oracle).sum(-1)
            a, b = (signature(center_window(frontend, exact + SIGNATURE_NOISE_DOSE * (wave - exact)))
                    for wave in (raw, other))
            similarities = a @ b.T
            matched = similarities.diagonal()
            others = (similarities.sum(-1) - matched) / max(len(matched) - 1, 1)
            values += (base_error, result_error, matched, others)
        rows.extend(torch.stack(values, dim=-1).tolist())
    metrics = np.asarray(rows)
    metric_count = len(holdout_metrics(head, signature))
    if metrics.shape[1:] != (metric_count,) or not np.isfinite(metrics).all():
        raise ValueError('Expected finite full-band phase holdout metrics')
    return dict(n=len(metrics), mean_center_power=metrics.mean(0).tolist(),
                median_center_power=np.median(metrics, axis=0).tolist())


def fit(rt):
    root, source = (Path(rt[key]) for key in ('run_root', 'source_root'))
    contract = source_contract(source)
    data, rx, ids, _ = source_role(source, contract, 'U_s')
    parent, threshold = exact_shape_parent(rt, contract)
    torch.manual_seed(SEED)
    complex_shape = rt.get('complex_shape', False)
    head = MultiscalePhaseResidual(parent, complex_shape=complex_shape).to(DEVICE)
    dura = dura_model(Path(rt['dura_parent']), contract, DEVICE).eval().requires_grad_(False)
    frontend, _ = source_tools(rt, DEVICE)
    frontend.requires_grad_(False)
    panels, excluded, calibration = exact_panels(rx, private=True, expand_private=True)
    signature_phase = rt.get('signature_phase', False)
    signature_distill = rt.get('signature_distill', False)
    signature_cross_channel = rt.get('signature_cross_channel', False)
    recovery_cross_channel = rt.get('recovery_cross_channel', False)
    baseline = (load_signature(Path(rt['signature_source_root']), contract)
                if signature_distill or signature_cross_channel else None)
    signature = baseline if signature_distill else None

    row = panels[-1, 0]
    packet = ids[row], rx[row], data[row]
    primary, truth = components(TRAIN_NAMESPACE, VIEWS[-1], packet)
    bind_redraw_simulator(rt['release_root'])
    raw, second, exact = training_views(VIEWS[-1], packet)
    if not (np.array_equal(raw, primary) and np.array_equal(exact, truth)
            and not np.array_equal(raw, second) and not np.array_equal(exact, second)):
        raise ValueError('Multiscale phase requires an independent noisy view on the original source replay')
    second_exact = exact
    if signature_cross_channel or recovery_cross_channel:
        if recovery_cross_channel:
            first, peer, first_exact, quiet = recovery_views(VIEWS[-1], packet, cross_channel=True)
            if not (np.array_equal(first, raw) and np.array_equal(first_exact, exact)):
                raise ValueError('Cross-channel recovery changed the registered primary source replay')
            second, second_exact = peer, quiet
        else:
            peer, quiet = signature_peer(VIEWS[-1], packet, 'signature-train-peer')
        if (not (np.isfinite(peer).all() and np.isfinite(quiet).all()) or np.array_equal(quiet, exact)
                or np.array_equal(peer, quiet) or np.array_equal(peer, raw)):
            raise ValueError('Independent channel needs genuinely different signal and noise for the source packet')
    raw, other, exact, other_exact = (as_iq(x[None]) for x in (raw, second, exact, second_exact))
    with torch.no_grad():
        example = phase_examples(head, dura, raw, exact)
        _, edit, target = phase_update(head, example)
        risk = loss(head, frontend, phase_examples(head, dura, other, other_exact), signature, distill=signature_distill)
        actual, _ = variants(raw, head, dura, threshold, phase_anchor=True)
        original, _ = variants(raw, parent, dura, threshold, phase_anchor=True)
        if (torch.count_nonzero(edit) or not torch.count_nonzero(target) or not risk.isfinite()
                or not all(torch.equal(a, b) for a, b in zip(actual, original, strict=True))):
            raise ValueError('Real phase smoke must reproduce R31 at zero initial edit')
    write(root / 'smoke.json', dict(status='PASS', source_role='U_s', target_reads=0,
                                   r31_initial_parity=True, multiscale_phase=True, signature_phase=signature_phase,
                                   signature_distill=signature_distill,
                                   signature_cross_channel=signature_cross_channel,
                                   recovery_cross_channel=recovery_cross_channel,
                                   complex_shape=complex_shape,
                                   independent_student_noise=True))
    print('OBSERVATION_MULTISCALE_PHASE_SMOKE PASS', flush=True)

    caches = ([], [])
    view_builder = partial(recovery_views, cross_channel=recovery_cross_channel)
    with ThreadPoolExecutor(max_workers=6) as workers:
        for scene, rows in zip(VIEWS, panels, strict=True):
            for raw_a, raw_b, exact_a, exact_b in batch_views(data, ids, rx, rows, scene, workers,
                                                           view_builder=view_builder):
                for cache, observed, exact in zip(caches, (raw_a, raw_b), (exact_a, exact_b), strict=True):
                    cache.append(tuple(x.cpu() for x in phase_examples(head, dura, observed, exact)))
            print('OBSERVATION_MULTISCALE_PHASE_CACHE', scene, len(rows), flush=True)
    pools = tuple(tuple(torch.cat(column) for column in zip(*cache, strict=True)) for cache in caches)
    del caches
    steps, width = update_budget(rt), panels.shape[1]
    if signature_phase and signature is None:
        peers = None
        if signature_cross_channel:
            with ThreadPoolExecutor(max_workers=6) as workers:
                peers = signature_peer_cache(data, ids, rx, panels, frontend, workers)
        signature = pretrain_signature(root, frontend, pools, width, peers)
        del peers
    if signature_cross_channel:
        with ThreadPoolExecutor(max_workers=6) as workers:
            evidence = signature_channel_holdout(data, ids, rx, excluded, frontend, workers, signature, baseline)
        write(root / 'source-signature-channel-holdout.json', evidence)
    rng = np.random.default_rng(PRIVATE_PANEL_SEED + 11)
    optimizer = torch.optim.AdamW(head.refinement.parameters(), lr=1e-4, weight_decay=1e-4)
    for step in range(1, steps + 1):
        scene = (step - 1) % len(VIEWS)
        rows = torch.tensor((rng.choice(width, BATCH, replace=False) + width * scene).tolist(), dtype=torch.long)
        first, second = (loss(head, frontend, tuple(x[rows].to(DEVICE) for x in pool),
                              signature, distill=signature_distill or signature_cross_channel) for pool in pools)
        risk = .6 * first + .4 * second
        optimizer.zero_grad(set_to_none=True)
        risk.backward()
        gradient = torch.nn.utils.clip_grad_norm_(head.refinement.parameters(), 1., error_if_nonfinite=True)
        if step == FIRST_NOISY_UPDATE and not gradient > 0:
            raise ValueError('The first noisy multiscale phase step must use its teacher')
        optimizer.step()
        if step <= FIRST_NOISY_UPDATE or step % 512 == 0:
            print('OBSERVATION_MULTISCALE_PHASE_UPDATE', step, float(risk.detach()), flush=True)
    del pools
    with (root / 'observation-anchor.pt').open('xb') as stream:
        torch.save(head.refinement.state_dict(), stream)
    with ThreadPoolExecutor(max_workers=6) as workers:
        evidence = {scene: holdout(head, dura, threshold, frontend, batch_views(
            data, ids, rx, excluded, scene, workers, view_builder=training_views,
        ), signature) for scene in (VIEWS[0], VIEWS[1], VIEWS[-1])}
        if recovery_cross_channel:
            independent = {scene: holdout(head, dura, threshold, frontend, batch_views(
                data, ids, rx, excluded, scene, workers, view_builder=recovery_peer_holdout_views,
            )) for scene in (VIEWS[1], VIEWS[-1])}
            write(root / 'source-u-channel-holdout.json', dict(
                source_role='U_s', target_reads=0, metrics=list(holdout_metrics(head)), by_scene=independent,
            ))
    metric_names = holdout_metrics(head, signature)
    write(root / 'source-u-holdout.json', dict(source_role='U_s', target_reads=0, metrics=list(metric_names), by_scene=evidence))
    write(root / 'fit.json', dict(
        status='SOURCE_FROZEN', seed=SEED, steps=steps, threshold=threshold, source_role='U_s',
        physical_packets=int(panels.size), heldout_packets=len(excluded), clean_calibration=calibration, calibration_reused=True,
        student_views=2, independent_student_noise=True, noise_amplitudes=list(NOISE_AMPLITUDES),
        parameters=sum(p.numel() for p in head.parameters()),
        trainable_parameters=sum(p.numel() for p in head.refinement.parameters()),
        target_reads=0, F_reads=0, TX_reads=0, V_reads=0, source_contract=contract['protocol'], parent=DURA_RUN,
        paired_identity=True, peer_reference=True, expanded_peer=True, center_phase=True, noise_redraw=True,
        wiener_exact_shape=True, exact_shape_parent=WIENER_SHAPE_RUN, multiscale_phase=True,
        signature_phase=signature_phase, signature_distill=signature_distill,
        signature_steps=SIGNATURE_STEPS if signature_phase and not signature_distill else 0,
        signature_parent=SIGNATURE_PHASE_RUN if signature_distill else None,
        signature_cross_channel=signature_cross_channel,
        recovery_cross_channel=recovery_cross_channel,
        complex_shape=complex_shape,
        signature_holdout_control=SIGNATURE_PHASE_RUN if signature_cross_channel else None,
    ))
