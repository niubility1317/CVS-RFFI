"""Train a receive-domain residual beyond R78 using simulator source pairs."""

from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch import nn

from experiments.cric_dura_comparison.io import read, write
from .full_packet_views import source_role
from .w24_multiscale_phase_fit import balanced_complex_error, recovery_views
from .w24_observation_anchor_run import (
    BATCH, DEVICE, DURA_RUN, RECEIVED_BAND_MIXER_RUN, SEED, VIEWS, dura_model, frozen_head,
    source_contract, source_tools,
)
from .w24_observation_exact_fit import PRIVATE_PANEL_SEED, batch_views, exact_panels
from .w24_observation_residual import keep_low_noise, observation_context, offband_power
from .w24_received_band_mixer_fit import frozen_mixer
from .w24_received_complement import ReceivedComplement, projection_frame, span_component
from .w24_solver_amplitude_fit import readout_error


STEPS = 4096
FIT_FILE = 'solver-received-complement.pt'
OBJECTIVE = 'source_simulator_received_complement_v1'
METRICS = ('r78_error', 'missing_error', 'full_error', 'oracle_missing_error', 'oracle_full_error',
           'exact_r78_error', 'exact_full_error', 'native_exact_missing_fraction')


class FrozenComplementReadouts(nn.Module):
    def __init__(self, parent, module):
        super().__init__()
        self.parent = parent
        self.module = module

    def inputs(self, observed, r73, removed, predicted, *, exact_input=False):
        front, noise, estimates = self.parent.proposals(observed, r73, removed, predicted, exact_input=exact_input)
        mixer = self.parent.mixer
        features, basis = mixer.fields(front, noise, estimates)
        _, weight = mixer(features)
        anchor = mixer.reconstruct(front, basis, weight)
        return observed, anchor, noise, front, projection_frame(anchor, basis)

    def forward(self, observed, r73, removed, predicted, *, exact_input=False):
        return self.module(*self.inputs(observed, r73, removed, predicted, exact_input=exact_input))


def load_band_mixer(rt, contract, threshold, front):
    root = Path(rt['band_mixer_root'])
    if root != Path(rt['run_root']).parent / RECEIVED_BAND_MIXER_RUN:
        raise ValueError('Expected the fixed R78 fit under the registered runs root')
    return frozen_mixer(dict(rt, run_root=str(root)), contract, threshold, front)


@torch.no_grad()
def source_examples(model, dura, head, threshold, raw, exact, *, include_exact=False):
    scale, observed, *_, predicted = observation_context(dura, raw)
    reference = exact / scale
    active = offband_power(observed) > threshold
    removed = keep_low_noise(torch.zeros_like(observed), head(observed, predicted), active)
    ordinary = model.inputs(observed, observed - removed, removed, predicted)
    quiet = (model.inputs(observed, reference, observed - reference, predicted, exact_input=True)
             if include_exact else None)
    return ordinary, quiet, reference


def objective(module, frontend, inputs, exact, *, outputs=None):
    _, anchor, noise, _, frame = inputs
    missing, full = module(*inputs) if outputs is None else outputs
    full_target = module.constrain(exact - anchor, anchor, noise)
    missing_target = module.missing(exact - anchor, anchor, noise, frame)
    reference = readout_error(frontend, anchor, exact).clamp_min(1e-5)
    missing_visible = readout_error(frontend, missing, anchor + missing_target) / reference
    full_visible = readout_error(frontend, full, exact) / reference
    missing_native = balanced_complex_error(missing - anchor, missing_target, anchor)
    full_native = balanced_complex_error(full - anchor, full_target, anchor)
    return (.6 * full_visible + .15 * full_native + .18 * missing_visible + .07 * missing_native).mean()


@torch.no_grad()
def holdout(model, dura, head, threshold, frontend, batches):
    rows = []
    module = model.module
    for raw, _, exact, _ in batches:
        inputs, quiet, reference = source_examples(model, dura, head, threshold, raw, exact, include_exact=True)
        _, anchor, noise, _, frame = inputs
        missing, full = module(*inputs)
        oracle_missing = module.missing(reference - anchor, anchor, noise, frame)
        oracle_full = module.constrain(reference - anchor, anchor, noise)
        _, quiet_full = module(*quiet)
        waves = (anchor, missing, full, anchor + oracle_missing, anchor + oracle_full, quiet[1], quiet_full)
        errors = [readout_error(frontend, wave, reference) for wave in waves]
        fraction = oracle_missing.abs().square().sum(-1) / oracle_full.abs().square().sum(-1).clamp_min(1e-12)
        rows.extend(torch.stack((*errors, fraction), dim=-1).tolist())
    values = np.asarray(rows)
    if values.shape[1:] != (len(METRICS),) or not np.isfinite(values).all():
        raise ValueError('Invalid source-U receive complement holdout')
    return dict(n=len(values), mean=values.mean(0).tolist(), median=np.median(values, axis=0).tolist())


def fit(rt):
    root, source = (Path(rt[key]) for key in ('run_root', 'source_root'))
    contract = source_contract(source)
    data, rx, ids, _ = source_role(source, contract, 'U_s')
    head, threshold = frozen_head(rt, contract)
    head.requires_grad_(False)
    dura = dura_model(Path(rt['dura_parent']), contract, DEVICE).eval().requires_grad_(False)
    frontend, _ = source_tools(rt, DEVICE)
    frontend.requires_grad_(False)
    parent = load_band_mixer(rt, contract, threshold, head.parent)
    panels, excluded, calibration = exact_panels(rx, private=True)
    torch.manual_seed(SEED)
    module = ReceivedComplement().to(DEVICE)
    model = FrozenComplementReadouts(parent, module)
    view_builder = partial(recovery_views, cross_channel=True)

    with ThreadPoolExecutor(max_workers=6) as workers:
        raw, peer, exact, peer_exact = next(batch_views(data, ids, rx, panels[-1, :1], VIEWS[-1], workers,
                                                         view_builder=view_builder))
        inputs, _, reference = source_examples(model, dura, head, threshold, raw, exact)
        _, anchor, noise, _, frame = inputs
        wanted = module.missing(reference - anchor, anchor, noise, frame)
        if (torch.equal(raw, peer) or torch.equal(exact, peer_exact) or not wanted.abs().any()
                or span_component(wanted, frame).abs().max() > 2e-6
                or not all(torch.equal(wave, anchor) for wave in module(*inputs))
                or not objective(module, frontend, inputs, reference).isfinite()):
            raise ValueError('Real source complement needs independent channels, a nonzero outside-span oracle and zero edit')
        write(root / 'smoke.json', dict(status='PASS', source_role='U_s', target_reads=0,
              exact_zero_edit=True, orthogonal_missing=True, independent_channel=True))
        print('OBSERVATION_COMPLEMENT_SMOKE PASS', flush=True)
        caches = ([], [], [])
        for scene, rows in zip(VIEWS, panels, strict=True):
            for raw, peer, exact, peer_exact in batch_views(data, ids, rx, rows, scene, workers,
                                                            view_builder=view_builder):
                first, quiet, reference = source_examples(model, dura, head, threshold, raw, exact, include_exact=True)
                second, _, peer_reference = source_examples(model, dura, head, threshold, peer, peer_exact)
                for pool, values, desired in zip(caches, (first, second, quiet),
                                                 (reference, peer_reference, reference), strict=True):
                    pool.append(tuple(item.cpu() for item in (*values, desired)))
            print('OBSERVATION_COMPLEMENT_CACHE', scene, len(rows), flush=True)
    pools = tuple(tuple(torch.cat(column) for column in zip(*cache, strict=True)) for cache in caches)
    del caches

    rng = np.random.default_rng(PRIVATE_PANEL_SEED + 1)
    optimizer = torch.optim.AdamW(module.parameters(), lr=1e-4, weight_decay=1e-4)
    width = panels.shape[1]
    for step in range(1, STEPS + 1):
        scene = (step - 1) % len(VIEWS)
        index = torch.tensor((rng.choice(width, BATCH, replace=False) + width * scene).tolist(), dtype=torch.long)
        optimizer.zero_grad(set_to_none=True)
        losses = []
        for pool, weight in zip(pools, (.425, .425, .15), strict=True):
            *inputs, exact = (item[index].to(DEVICE) for item in pool)
            loss = weight * objective(module, frontend, inputs, exact)
            loss.backward()
            losses.append(loss.detach())
        grad = nn.utils.clip_grad_norm_(module.parameters(), 1., error_if_nonfinite=True)
        if step == 2 and not grad > 0:
            raise ValueError('First practical receive-complement update needs a nonzero gradient')
        optimizer.step()
        if step <= 2 or step % 512 == 0:
            print('OBSERVATION_COMPLEMENT_UPDATE', step, float(sum(losses)), flush=True)
    del pools

    with (root / FIT_FILE).open('xb') as stream:
        torch.save(module.state_dict(), stream)
    with ThreadPoolExecutor(max_workers=6) as workers:
        moments = {scene: holdout(model, dura, head, threshold, frontend, batch_views(
            data, ids, rx, excluded, scene, workers, view_builder=view_builder,
        )) for scene in (VIEWS[0], VIEWS[1], VIEWS[-1])}
    write(root / 'source-u-holdout.json', dict(source_role='U_s', target_reads=0, metrics=list(METRICS), by_scene=moments))
    write(root / 'fit.json', dict(status='SOURCE_FROZEN', objective=OBJECTIVE, regime='source_only',
          source_role='U_s', source_contract=contract['protocol'], parent=DURA_RUN, band_mixer=RECEIVED_BAND_MIXER_RUN,
          seed=SEED, threshold=threshold, updates=STEPS, physical_packets=int(panels.size), heldout_packets=len(excluded),
          calibration=calibration, parameters=sum(p.numel() for p in module.parameters()),
          target_reads=0, F_reads=0, TX_reads=0, V_reads=0))


def frozen_complement(rt, contract, threshold, front):
    root = Path(rt['run_root'])
    record, smoke = read(root / 'fit.json'), read(root / 'smoke.json')
    keys = ('status', 'objective', 'regime', 'source_role', 'source_contract', 'parent', 'band_mixer',
            'seed', 'threshold', 'updates')
    expected = ('SOURCE_FROZEN', OBJECTIVE, 'source_only', 'U_s', contract['protocol'], DURA_RUN, RECEIVED_BAND_MIXER_RUN,
                SEED, threshold, STEPS)
    if (tuple(record[key] for key in keys) != expected
            or any(record[k] for k in ('target_reads', 'F_reads', 'TX_reads', 'V_reads')) or smoke['status'] != 'PASS'
            or not all(smoke[k] for k in ('exact_zero_edit', 'orthogonal_missing', 'independent_channel'))):
        raise ValueError('Expected the frozen source-only receive complement fit')
    module = ReceivedComplement().to(DEVICE)
    module.load_state_dict(torch.load(root / FIT_FILE, map_location=DEVICE, weights_only=True))
    parent = load_band_mixer(rt, contract, threshold, front)
    return FrozenComplementReadouts(parent, module).eval().requires_grad_(False)
