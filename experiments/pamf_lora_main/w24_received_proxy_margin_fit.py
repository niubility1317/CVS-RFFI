"""Compare a signed source-packet surrogate with matched waveform continuation."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments.cric_dura_comparison.io import read, write
from .full_packet_views import source_role
from .w24_multiscale_phase_fit import SIGNATURE_STEPS, center_window, recovery_views
from .w24_observation_anchor_run import (
    BATCH, DEVICE, DURA_RUN, RECEIVED_COMPLEMENT_RUN, SEED, SIGNATURE_CHANNEL_RUN, VIEWS, WIENER_SHAPE_RUN,
    dura_model, frozen_head, source_contract, source_tools,
)
from .w24_observation_exact_fit import PRIVATE_PANEL_SEED, batch_views, exact_panels
from .w24_observation_residual import keep_low_noise, observation_context, offband_power
from .w24_received_complement import ReceivedComplement
from .w24_received_complement_fit import frozen_complement, objective, source_examples
from .w24_received_proxy_margin import hard_negatives, proxy_direction, real_inner, signed_margin_loss
from .w24_solver_amplitude_fit import readout_error
from .w24_source_signature import SourceSignature


STEPS = 2048
FIT_FILE = 'solver-received-proxy-margin.pt'
OBJECTIVE = 'source_u_signed_packet_margin_v1'
PROXY_WEIGHT = .35
ARMS = ('waveform', 'signed')
METRICS = ('r79_error', 'waveform_error', 'signed_error', 'r79_proxy_loss', 'waveform_proxy_loss',
           'signed_proxy_loss', 'r79_proxy_sign', 'waveform_proxy_sign', 'signed_proxy_sign')


def load_parent(rt, contract, threshold, front):
    root = Path(rt['complement_root'])
    if root != Path(rt['run_root']).parent / RECEIVED_COMPLEMENT_RUN:
        raise ValueError('The R79 parent must be the registered source-only continuation')
    return frozen_complement(dict(rt, run_root=str(root)), contract, threshold, front)


def load_packet_comparator(rt, contract):
    root = Path(rt['packet_comparator_root'])
    if root != Path(rt['run_root']).parent / SIGNATURE_CHANNEL_RUN:
        raise ValueError('Expected the source-only cross-channel packet comparator')
    state, smoke = read(root / 'fit.json'), read(root / 'smoke.json')
    fields = ('status', 'signature_cross_channel', 'signature_phase', 'source_contract', 'source_role',
              'signature_steps', 'seed', 'exact_shape_parent')
    expected = ('SOURCE_FROZEN', True, True, contract['protocol'], 'U_s', SIGNATURE_STEPS, SEED, WIENER_SHAPE_RUN)
    if (tuple(state[key] for key in fields) != expected or smoke['status'] != 'PASS' or smoke['source_role'] != 'U_s'
            or any(state[key] for key in ('F_reads', 'TX_reads', 'V_reads', 'target_reads'))):
        raise ValueError('Invalid source-U packet comparator provenance')
    encoder = SourceSignature().to(DEVICE)
    encoder.load_state_dict(torch.load(root / 'source-signature.pt', map_location=DEVICE, weights_only=True))
    return encoder.eval().requires_grad_(False)


class FrozenProxyReadouts(nn.Module):
    def __init__(self, parent, arms):
        super().__init__()
        self.parent = parent
        self.arms = arms

    def forward(self, observed, r73, removed, predicted, *, exact_input=False):
        inputs = self.parent.inputs(observed, r73, removed, predicted, exact_input=exact_input)
        return tuple(self.arms[name](*inputs)[1] for name in ARMS)


def scene_examples(parent, dura, head, threshold, batches, *, quiet=True):
    caches = ([], [], []) if quiet else ([], [])
    for raw, peer, exact, peer_exact in batches:
        first, exact_example, a = source_examples(parent, dura, head, threshold, raw, exact, include_exact=quiet)
        second, _, b = source_examples(parent, dura, head, threshold, peer, peer_exact)
        views = ((first, a), (second, b))
        if quiet:
            views += ((exact_example, a),)
        for pool, (inputs, reference) in zip(caches, views, strict=True):
            pool.append(tuple(x.cpu() for x in (*inputs, reference)))
    return tuple(tuple(torch.cat(col) for col in zip(*pool, strict=True)) for pool in caches)


@torch.no_grad()
def scene_directions(encoder, frontend, views, rx):
    # Both independent exact views refer to the same registered physical source packet.
    def windows(waves):
        return torch.cat([center_window(frontend, part.to(DEVICE)) for part in waves.split(BATCH)])

    observed = [windows(view[1]) for view in views]
    exact = [windows(view[-1]) for view in views]
    same_rx = torch.tensor((rx[:, None] == rx[None, :]).tolist(), device=DEVICE, dtype=torch.bool)
    if not (same_rx.sum(-1) > 1).all():
        raise ValueError('Every source packet comparator needs another physical packet of its receiver')
    positives = [torch.cat([encoder(part) for part in signal.split(BATCH)]) for signal in exact]
    bank = F.normalize(positives[0] + positives[1], dim=-1)
    result = []
    for anchor, reference in zip(observed, exact, strict=True):
        anchors = torch.cat([encoder(part) for part in anchor.split(BATCH)])
        rivals = hard_negatives(anchors, bank, same_rx)
        pieces = [proxy_direction(encoder, a, e, b, r).cpu() for a, e, b, r in zip(
            anchor.split(BATCH), reference.split(BATCH), bank.split(BATCH), rivals.split(BATCH), strict=True,
        )]
        result.append(torch.cat(pieces))
    if not all(x.isfinite().all() for x in result):
        raise ValueError('Nonfinite source packet-comparison direction')
    return tuple(result)


@torch.no_grad()
def heldout(parent, arms, dura, head, threshold, frontend, encoder, batches, rx):
    views = scene_examples(parent, dura, head, threshold, batches, quiet=False)
    directions = scene_directions(encoder, frontend, views, rx)
    values = []
    for source, proxy in zip(views, directions, strict=True):
        for *inputs, exact, direction in zip(*(x.split(BATCH) for x in (*source, proxy)), strict=True):
            *inputs, exact, direction = (x.to(DEVICE) for x in (*inputs, exact, direction))
            baseline = center_window(frontend, inputs[1])
            reference = center_window(frontend, exact)
            outputs = [module(*inputs)[1] for module in (parent.module, *(arms[key] for key in ARMS))]
            windows = [center_window(frontend, output) for output in outputs]
            wanted = real_inner(reference - baseline, direction)
            target_power = real_inner(reference - baseline, reference - baseline)
            scale = wanted.square() + .0003 * target_power + 1e-8
            coeffs = [real_inner(item - baseline, direction) for item in windows]
            rows = [*(readout_error(frontend, output, exact) for output in outputs),
                    *((value - wanted).square() / scale for value in coeffs),
                    *((value * wanted > 0).float() for value in coeffs)]
            values.extend(torch.stack(rows, dim=-1).tolist())
    data = np.asarray(values)
    if data.shape[1:] != (len(METRICS),) or not np.isfinite(data).all():
        raise ValueError('Invalid source-U signed proxy holdout')
    return dict(n_physical=len(rx), n_views=len(data), mean=data.mean(0).tolist())


def fit(rt):
    root, source = (Path(rt[key]) for key in ('run_root', 'source_root'))
    contract = source_contract(source)
    raw_u, rx, ids, _ = source_role(source, contract, 'U_s')
    head, threshold = frozen_head(rt, contract)
    head.requires_grad_(False)
    dura = dura_model(Path(rt['dura_parent']), contract, DEVICE).eval().requires_grad_(False)
    frontend, _ = source_tools(rt, DEVICE)
    frontend.requires_grad_(False)
    parent = load_parent(rt, contract, threshold, head.parent)
    encoder = load_packet_comparator(rt, contract)
    panels, excluded, _ = exact_panels(rx, private=True)
    arms = nn.ModuleDict({key: deepcopy(parent.module).requires_grad_(True) for key in ARMS})
    view_builder = partial(recovery_views, cross_channel=True)
    with ThreadPoolExecutor(max_workers=6) as workers:
        sample = panels[-1, :]
        # Two same-receiver packets suffice to check the full surrogate before building any fit cache.
        sample = sample[rx[sample] == rx[sample[0]]][:2]
        batch = next(batch_views(raw_u, ids, rx, sample, VIEWS[-1], workers, view_builder=view_builder))
        primary, peer, target, peer_target = batch
        initial, _, reference = source_examples(parent, dura, head, threshold, primary, target)
        views = scene_examples(parent, dura, head, threshold, [batch], quiet=False)
        directions = scene_directions(encoder, frontend, views, rx[sample])
        with torch.no_grad():
            frozen = parent.module(*initial)[1]
            initial_equal = all(torch.equal(frozen, arms[key](*initial)[1]) for key in ARMS)
        direction = directions[0].to(DEVICE)
        loss = signed_margin_loss(center_window(frontend, arms['signed'](*initial)[1]),
                                  center_window(frontend, initial[1]), center_window(frontend, reference), direction)
        gradient, = torch.autograd.grad(loss, (arms['signed'].output.weight,))
        if (torch.equal(primary, peer) or torch.equal(target, peer_target) or not initial_equal
                or not gradient.isfinite().all() or not gradient.abs().any()):
            raise ValueError('Real source signed-margin smoke requires distinct channel references and a surrogate gradient')
        write(root / 'smoke.json', dict(status='PASS', source_role='U_s', target_reads=0,
              R79_weight_parity=True, independent_channels=True, signed_gradient=True, F_reads=0))
        print('OBSERVATION_PROXY_MARGIN_SMOKE PASS', flush=True)
        cached = []
        for scene, rows in zip(VIEWS, panels, strict=True):
            batches = batch_views(raw_u, ids, rx, rows, scene, workers, view_builder=view_builder)
            views = scene_examples(parent, dura, head, threshold, batches)
            proxies = scene_directions(encoder, frontend, views[:2], rx[rows])
            cached.append((views, proxies))
            print('OBSERVATION_PROXY_MARGIN_CACHE', scene, len(rows), flush=True)

    rng = np.random.default_rng(PRIVATE_PANEL_SEED + 79)
    optimizers = {key: torch.optim.AdamW(arms[key].parameters(), lr=5e-5, weight_decay=1e-4) for key in ARMS}
    for step in range(1, STEPS + 1):
        scene_index = (step - 1) % len(VIEWS)
        views, proxies = cached[scene_index]
        selected = torch.tensor(rng.choice(panels.shape[1], BATCH, replace=False).tolist(), dtype=torch.long)
        inputs = [tuple(x[selected].to(DEVICE) for x in view) for view in views]
        direction = [x[selected].to(DEVICE) for x in proxies]
        losses = {}
        for key, optimizer in optimizers.items():
            module = arms[key]
            optimizer.zero_grad(set_to_none=True)
            values = []
            for i, (*features, exact) in enumerate(inputs):
                outputs = module(*features)
                loss = objective(module, frontend, features, exact, outputs=outputs)
                if key == 'signed' and i < 2 and scene_index:
                    reference = center_window(frontend, exact)
                    base = center_window(frontend, features[1])
                    proxy = signed_margin_loss(center_window(frontend, outputs[1]), base, reference, direction[i])
                    loss = (1 - PROXY_WEIGHT) * loss + PROXY_WEIGHT * proxy
                weighted = (.425 if i < 2 else .15) * loss
                weighted.backward()
                values.append(weighted.detach())
            nn.utils.clip_grad_norm_(module.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            losses[key] = float(sum(values))
        if step <= 2 or step % 512 == 0:
            print('OBSERVATION_PROXY_MARGIN_UPDATE', step, losses, flush=True)
    del cached

    with (root / FIT_FILE).open('xb') as stream:
        torch.save(arms.state_dict(), stream)
    with ThreadPoolExecutor(max_workers=6) as workers:
        evidence = {scene: heldout(parent, arms, dura, head, threshold, frontend, encoder,
            batch_views(raw_u, ids, rx, excluded, scene, workers, view_builder=view_builder), rx[excluded])
            for scene in (VIEWS[0], VIEWS[1], VIEWS[-1])}
    write(root / 'source-u-holdout.json', dict(source_role='U_s', target_reads=0, metrics=list(METRICS), by_scene=evidence))
    write(root / 'fit.json', dict(status='SOURCE_FROZEN', objective=OBJECTIVE, source_role='U_s', regime='source_only',
          source_contract=contract['protocol'], parent=DURA_RUN, complement=RECEIVED_COMPLEMENT_RUN,
          comparator=SIGNATURE_CHANNEL_RUN, seed=SEED, threshold=threshold, updates_per_arm=STEPS, arms=list(ARMS),
          physical_packets=int(panels.size), heldout_packets=len(excluded), proxy_weight=PROXY_WEIGHT,
          parameters_per_arm=sum(p.numel() for p in arms['signed'].parameters()),
          target_reads=0, F_reads=0, TX_reads=0, V_reads=0))


def frozen_proxy(rt, contract, threshold, front):
    root = Path(rt['run_root'])
    record, smoke = read(root / 'fit.json'), read(root / 'smoke.json')
    keys = ('status', 'objective', 'source_role', 'regime', 'source_contract', 'parent', 'complement',
            'comparator', 'seed', 'threshold', 'updates_per_arm', 'arms', 'proxy_weight')
    expected = ('SOURCE_FROZEN', OBJECTIVE, 'U_s', 'source_only', contract['protocol'], DURA_RUN,
                RECEIVED_COMPLEMENT_RUN, SIGNATURE_CHANNEL_RUN, SEED, threshold, STEPS, list(ARMS), PROXY_WEIGHT)
    if (tuple(record[key] for key in keys) != expected
            or any(record[k] for k in ('target_reads', 'F_reads', 'TX_reads', 'V_reads')) or smoke['status'] != 'PASS'
            or not all(smoke[k] for k in ('R79_weight_parity', 'independent_channels', 'signed_gradient'))):
        raise ValueError('Expected the same-source frozen paired proxy-margin weights')
    arms = nn.ModuleDict({key: ReceivedComplement() for key in ARMS}).to(DEVICE)
    arms.load_state_dict(torch.load(root / FIT_FILE, map_location=DEVICE, weights_only=True))
    return FrozenProxyReadouts(load_parent(rt, contract, threshold, front), arms).eval().requires_grad_(False)


def source_e104_margin(reader, refiner, head, dura, threshold, raw, exact, outputs):
    """Frozen source-only audit. This is called after fitting, never by fit."""
    from .w24_dura_margin_audit import dot, input_window, margin_direction

    scale, observed, *_, predicted = observation_context(dura, raw)
    active = offband_power(observed) > threshold
    removed = keep_low_noise(torch.zeros_like(observed), head(observed, predicted), active)
    inputs = refiner.parent.inputs(observed, observed - removed, removed, predicted)
    base, historic = (keep_low_noise(raw, wave * scale, active)
                      for wave in (inputs[1], refiner.parent.module(*inputs)[1]))
    a, e, *scored = (input_window(wave) for wave in (base, exact, historic, *outputs))
    unit, _, _ = margin_direction(reader, a, e)
    target = dot(e - a, unit)
    estimates = [dot(value - a, unit) for value in scored]
    result = torch.stack((target, *estimates), dim=-1)
    if not result.isfinite().all():
        raise ValueError('Nonfinite frozen E104 source margin diagnostic')
    return result.tolist()
