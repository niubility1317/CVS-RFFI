"""Fit a source-only gate over the frozen R31, R73, and R77 receive-domain path."""

from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch import nn

from experiments.cric_dura_comparison.io import read, write
from .full_packet_views import source_role
from .w24_multiscale_phase_fit import recovery_views
from .w24_observation_anchor_run import (
    BATCH, DEVICE, DURA_RUN, MULTISCALE_COMPLEX_RUN, RECEIVED_CONTINUATION_RUN, SEED, VIEWS,
    WIENER_SHAPE_RUN, dura_model, frozen_head, source_contract, source_tools,
)
from .w24_observation_exact_fit import PRIVATE_PANEL_SEED, batch_views, exact_panels
from .w24_observation_residual import keep_low_noise, observation_context, offband_power
from .w24_received_band_mixer import ReceivedBandMixer, band_quadratic, band_risk, minimize_band_risk
from .w24_received_unroll_fit import frozen_received_unroll
from .w24_solver_amplitude_fit import readout_error


STEPS = 4096
FIT_FILE = 'solver-received-band-mixer.pt'
OBJECTIVE = 'source_simulator_received_band_risk_v1'
METRICS = ('r31_error', 'r73_error', 'r77_error', 'shared_error', 'band_error', 'oracle_band_error',
           'exact_r77_error', 'exact_band_error', 'band_weight', 'exact_band_weight')


class FrozenBandReadouts(nn.Module):
    def __init__(self, front, continuation, mixer, threshold):
        super().__init__()
        self.front = front
        self.continuation = continuation
        self.mixer = mixer
        self.threshold = threshold

    def proposals(self, observed, r73, removed, predicted, *, exact_input=False):
        if exact_input:
            anchor, noise = r73, removed
        else:
            active = offband_power(observed) > self.threshold
            noise = keep_low_noise(torch.zeros_like(observed), self.front(observed, predicted), active)
            anchor = observed - noise
        _, r77 = self.continuation(observed, r73, removed)
        return anchor, noise, (r73, r77)

    def forward(self, observed, r73, removed, predicted, *, exact_input=False):
        anchor, noise, estimates = self.proposals(observed, r73, removed, predicted, exact_input=exact_input)
        features, basis = self.mixer.fields(anchor, noise, estimates)
        return tuple(self.mixer.reconstruct(anchor, basis, w) for w in self.mixer(features))


def load_continuation(rt, contract, threshold):
    root = Path(rt['continuation_root'])
    if root != Path(rt['run_root']).parent / RECEIVED_CONTINUATION_RUN:
        raise ValueError('Expected the fixed R77 fit under the registered runs root')
    parent_rt = dict(run_root=str(root), received_continuation=True)
    return frozen_received_unroll(parent_rt, contract, threshold)


@torch.no_grad()
def source_view(rt_model, dura, head, threshold, raw, exact, *, include_exact=False):
    scale, observed, *_, predicted = observation_context(dura, raw)
    active = offband_power(observed) > threshold
    removed = keep_low_noise(torch.zeros_like(observed), head(observed, predicted), active)
    reference = exact / scale
    ordinary = rt_model.proposals(observed, observed - removed, removed, predicted)
    quiet = (rt_model.proposals(observed, reference, observed - reference, predicted, exact_input=True)
             if include_exact else None)
    return ordinary, quiet, reference


@torch.no_grad()
def cache_row(model, frontend, terms, reference):
    anchor, noise, estimates = terms
    features, basis = model.fields(anchor, noise, estimates)
    return features, *band_quadratic(frontend, anchor, basis, reference)


@torch.no_grad()
def holdout(model, dura, head, threshold, frontend, batches):
    rows = []
    mixer = model.mixer
    for raw, _, exact, _ in batches:
        ordinary, quiet, reference = source_view(model, dura, head, threshold, raw, exact, include_exact=True)
        anchor, removed, estimates = ordinary
        features, basis = mixer.fields(anchor, removed, estimates)
        shared, local = mixer(features)
        oracle = minimize_band_risk(band_quadratic(frontend, anchor, basis, reference))
        quiet_anchor, quiet_removed, quiet_estimates = quiet
        quiet_features, quiet_basis = mixer.fields(quiet_anchor, quiet_removed, quiet_estimates)
        _, quiet_gate = mixer(quiet_features)
        mixed = [mixer.reconstruct(anchor, basis, w) for w in (shared, local, oracle)]
        quiet_mix = mixer.reconstruct(quiet_anchor, quiet_basis, quiet_gate)
        waves = (anchor, *estimates, *mixed, quiet_estimates[-1], quiet_mix)
        errors = [readout_error(frontend, wave, reference) for wave in waves]
        rows.extend(torch.stack((*errors, local.sum(-1).mean((-2, -1)),
                                 quiet_gate.sum(-1).mean((-2, -1))), dim=-1).tolist())
    values = np.asarray(rows)
    if values.shape[1:] != (len(METRICS),) or not np.isfinite(values).all():
        raise ValueError('Invalid source-U band risk holdout')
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
    continuation = load_continuation(rt, contract, threshold)
    panels, excluded, calibration = exact_panels(rx, private=True)
    torch.manual_seed(SEED)
    mixer = ReceivedBandMixer().to(DEVICE)
    model = FrozenBandReadouts(head.parent, continuation, mixer, threshold)
    view_builder = partial(recovery_views, cross_channel=True)

    with ThreadPoolExecutor(max_workers=6) as workers:
        raw, peer, exact, peer_exact = next(batch_views(data, ids, rx, panels[-1, :1], VIEWS[-1], workers,
                                                         view_builder=view_builder))
        ordinary, _, reference = source_view(model, dura, head, threshold, raw, exact)
        baseline, noise, estimates = ordinary
        features, basis = mixer.fields(baseline, noise, estimates)
        sample_weight = torch.linspace(0., .46, features[..., :2].numel(), device=features.device)
        sample_weight = sample_weight.reshape_as(features[..., :2])
        quadratic = band_quadratic(frontend, baseline, basis, reference)
        formed = mixer.reconstruct(baseline, basis, sample_weight)
        def direct_risk(wave):
            return .25 * (wave - reference).abs().square().mean(-1) + .75 * readout_error(frontend, wave, reference)

        starting_risk = direct_risk(baseline)
        risk_change = (direct_risk(formed) - starting_risk) / (starting_risk + 1e-5)
        measured = band_risk(sample_weight, quadratic)
        if (torch.equal(raw, peer) or torch.equal(exact, peer_exact) or torch.equal(baseline, estimates[0])
                or not torch.allclose(measured, risk_change, atol=2e-5, rtol=2e-4)
                or not all(torch.equal(mixer.reconstruct(baseline, basis, w), baseline) for w in mixer(features))):
            raise ValueError('Real source band-mixer smoke needs independent channels, linear center and zero-edit identity')
        write(root / 'smoke.json', dict(status='PASS', source_role='U_s', target_reads=0,
              exact_zero_edit=True, linear_center=True, independent_channel=True))
        print('OBSERVATION_BAND_MIXER_SMOKE PASS', flush=True)
        with torch.no_grad():
            mixer.network[-1].bias[-1] = .05
        caches = ([], [], [])
        for scene, rows in zip(VIEWS, panels, strict=True):
            for raw, peer, exact, peer_exact in batch_views(data, ids, rx, rows, scene, workers,
                                                            view_builder=view_builder):
                first, quiet, reference = source_view(model, dura, head, threshold, raw, exact, include_exact=True)
                second, _, peer_reference = source_view(model, dura, head, threshold, peer, peer_exact)
                for pool, terms, desired in zip(caches, (first, second, quiet),
                                                (reference, peer_reference, reference), strict=True):
                    pool.append(tuple(item.cpu() for item in cache_row(mixer, frontend, terms, desired)))
            print('OBSERVATION_BAND_MIXER_CACHE', scene, len(rows), flush=True)
    pools = tuple(tuple(torch.cat(column).to(DEVICE) for column in zip(*cache, strict=True)) for cache in caches)
    del caches

    def risk(pool, index):
        features, gram, cross = (item[index] for item in pool)
        shared, local = mixer(features)
        return (.25 * band_risk(shared, (gram, cross)) + .75 * band_risk(local, (gram, cross))).mean()

    rng = np.random.default_rng(PRIVATE_PANEL_SEED + 1)
    optimizer = torch.optim.AdamW(mixer.parameters(), lr=2e-4, weight_decay=1e-4)
    width = panels.shape[1]
    for step in range(1, STEPS + 1):
        scene = (step - 1) % len(VIEWS)
        rows = (rng.choice(width, BATCH, replace=False) + width * scene).tolist()
        index = torch.tensor(rows, device=DEVICE, dtype=torch.long)
        losses = [risk(pool, index) for pool in pools]
        loss = .45 * losses[0] + .45 * losses[1] + .1 * losses[2]
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad = nn.utils.clip_grad_norm_(mixer.parameters(), 1., error_if_nonfinite=True)
        if step == 2 and not grad > 0:
            raise ValueError('First practical band-mixer update needs a nonzero gradient')
        optimizer.step()
        if step <= 2 or step % 512 == 0:
            print('OBSERVATION_BAND_MIXER_UPDATE', step, float(loss.detach()), flush=True)

    with (root / FIT_FILE).open('xb') as stream:
        torch.save(mixer.state_dict(), stream)
    with ThreadPoolExecutor(max_workers=6) as workers:
        moments = {scene: holdout(model, dura, head, threshold, frontend, batch_views(
            data, ids, rx, excluded, scene, workers, view_builder=view_builder,
        )) for scene in (VIEWS[0], VIEWS[1], VIEWS[-1])}
    write(root / 'source-u-holdout.json', dict(source_role='U_s', target_reads=0, metrics=list(METRICS), by_scene=moments))
    write(root / 'fit.json', dict(status='SOURCE_FROZEN', objective=OBJECTIVE, regime='source_only',
          source_role='U_s', source_contract=contract['protocol'], parent=DURA_RUN, observer=WIENER_SHAPE_RUN,
          shape_parent=MULTISCALE_COMPLEX_RUN, continuation=RECEIVED_CONTINUATION_RUN, seed=SEED, threshold=threshold,
          updates=STEPS, physical_packets=int(panels.size), heldout_packets=len(excluded), calibration=calibration,
          parameters=sum(p.numel() for p in mixer.parameters()), target_reads=0, F_reads=0, TX_reads=0, V_reads=0))


def frozen_mixer(rt, contract, threshold, front):
    root = Path(rt['run_root'])
    record, smoke = read(root / 'fit.json'), read(root / 'smoke.json')
    keys = ('status', 'objective', 'regime', 'source_role', 'source_contract', 'parent', 'observer', 'shape_parent',
            'continuation', 'seed', 'threshold', 'updates')
    expected = ('SOURCE_FROZEN', OBJECTIVE, 'source_only', 'U_s', contract['protocol'], DURA_RUN, WIENER_SHAPE_RUN,
                MULTISCALE_COMPLEX_RUN, RECEIVED_CONTINUATION_RUN, SEED, threshold, STEPS)
    if (tuple(record[key] for key in keys) != expected or any(record[k] for k in ('target_reads', 'F_reads', 'TX_reads', 'V_reads'))
            or smoke['status'] != 'PASS'
            or not all(smoke[k] for k in ('exact_zero_edit', 'linear_center', 'independent_channel'))):
        raise ValueError('Expected frozen source-only R31/R73/R77 band controls')
    mixer = ReceivedBandMixer().to(DEVICE)
    mixer.load_state_dict(torch.load(root / FIT_FILE, map_location=DEVICE, weights_only=True))
    return FrozenBandReadouts(front, load_continuation(rt, contract, threshold), mixer, threshold).eval().requires_grad_(False)
