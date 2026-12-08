"""Fit matched R31 residuals with local signed phase and phase-increment supervision."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch import nn

from experiments.cric_dura_comparison.io import read, write

from .full_packet_views import source_role
from .w24_observation_anchor_run import (
    BATCH, DEVICE, SEED, VIEWS, WIENER_SHAPE_RUN, dura_model, exact_shape_parent,
    source_contract, source_tools,
)
from .w24_observation_exact_fit import PRIVATE_PANEL_SEED, exact_panels
from .w24_observation_residual import chirp_shape
from .w24_r31_context_prior_fit import source_batches
from .w24_r31_residual_split import BiasInnovationResidual
from .w24_r31_residual_split_fit import error


STEPS = 2560
ARMS = ('waveform', 'direction', 'direction_increment')
FIT_FILE = 'r31-local-direction.pt'
OBJECTIVE = 'r31_same_packet_local_signed_phase_v1'
TILE_POINTS = 24
ANGLE_WEIGHT = .25
HOLDOUT_METRICS = ('weighted_waveform_error', 'w24_correction_cosine',
                   'local_phase_alignment', 'local_increment_alignment')


class FrozenDirection(nn.Module):
    def __init__(self):
        super().__init__()
        initial = BiasInnovationResidual()
        self.arms = nn.ModuleDict({key: deepcopy(initial) for key in ARMS})

    def forward(self, *inputs):
        anchor = inputs[2]
        return tuple(anchor + sum(arm(*inputs)) for arm in self.arms.values())


def angular_tiles(frontend, anchor, update):
    """Tile the linearized phase change without crossing the W24 aperture boundaries."""
    cross = (frontend.aperture(update) * anchor.conj()).imag
    phase = cross / anchor.abs().square().clamp_min(.02**2)
    return phase.unflatten(-1, (-1, TILE_POINTS))


def local_alignment(predicted, desired):
    target_power = desired.square().sum(-1)
    prediction_power = predicted.square().sum(-1)
    overlap = (predicted * desired).sum(-1)
    # A soft denominator retains a finite gradient at the zero-residual initialization.
    alignment = overlap / ((prediction_power + .04 * target_power + 1e-7)
                           * target_power.clamp_min(1e-7)).sqrt()
    weight = target_power / (target_power + 1e-4)
    return (alignment * weight).sum((-2, -1)) / weight.sum((-2, -1)).clamp_min(1e-6)


def loss(frontend, anchor, proposal, reference, active, arm):
    denominator = error(frontend, anchor, reference).clamp_min(1e-5)
    waveform = (error(frontend, proposal, reference) / denominator).mean()
    if arm == 'waveform':
        return waveform
    basis = frontend.aperture(anchor)
    prediction = angular_tiles(frontend, basis, proposal - anchor)
    desired = angular_tiles(frontend, basis, chirp_shape(reference - anchor, anchor))
    alignment = local_alignment(prediction, desired)
    if arm == 'direction_increment':
        increments = local_alignment(prediction.diff(dim=-1), desired.diff(dim=-1))
        alignment = .5 * (alignment + increments)
    angular = (active * (1. - alignment)).sum() / active.sum().clamp_min(1)
    return waveform + ANGLE_WEIGHT * angular


def holdout_metrics(frontend, inputs, reference, module):
    anchor = inputs[2]
    basis = frontend.aperture(anchor)
    target = frontend.aperture(reference - anchor).flatten(1)
    direction = angular_tiles(frontend, basis, chirp_shape(reference - anchor, anchor))
    stats = []
    for wave in (anchor, *module(*inputs)):
        edit = frontend.aperture(wave - anchor).flatten(1)
        cosine = (edit.conj() * target).real.sum(-1) / (edit.norm(dim=-1) * target.norm(dim=-1)).clamp_min(1e-12)
        phase = angular_tiles(frontend, basis, wave - anchor)
        stats.append(torch.stack((error(frontend, wave, reference), cosine, local_alignment(phase, direction),
                                  local_alignment(phase.diff(dim=-1), direction.diff(dim=-1))), dim=-1))
    return torch.stack(stats, dim=1)


def fit(rt):
    root, source = (Path(rt[key]) for key in ('run_root', 'source_root'))
    contract = source_contract(source)
    data, receivers, ids, _ = source_role(source, contract, 'U_s')
    head, threshold = exact_shape_parent(rt, contract)
    head.requires_grad_(False)
    dura = dura_model(Path(rt['dura_parent']), contract, DEVICE).eval().requires_grad_(False)
    frontend, _ = source_tools(rt, DEVICE)
    frontend.requires_grad_(False)
    panels, retained, _ = exact_panels(receivers, private=True)
    torch.manual_seed(SEED)
    model = FrozenDirection().to(DEVICE)
    caches = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        batch = source_batches(dura, head, threshold, data, ids, receivers, VIEWS[-1], panels[-1, :BATCH], pool)
        inputs, reference = next(batch)
        anchor, active = inputs[2], inputs[-1]
        if not active.any() or any(not torch.equal(wave, anchor) for wave in model(*inputs)):
            raise ValueError('Real low-urban smoke needs an active example and an exact R31 initialization')
        for name, arm in model.arms.items():
            candidate = anchor + sum(arm(*inputs))
            objective = loss(frontend, anchor, candidate, reference, active, name)
            parameters = (arm.shared.output.weight, arm.local.output.weight)
            gradients = torch.autograd.grad(objective, parameters)
            if any(not grad.isfinite().all() or not grad.abs().any() for grad in gradients):
                raise ValueError(f'Invalid real-source gradient for {name}')
        write(root / 'smoke.json', dict(status='PASS', source_role='U_s', R31_zero_edit=True,
              real_source_gradients=True, F_reads=0, target_reads=0))
        print('R31_LOCAL_DIRECTION_SMOKE PASS', flush=True)
        for scene, rows in zip(VIEWS, panels, strict=True):
            values = [tuple(item.cpu() for item in (*inputs, reference))
                      for inputs, reference in source_batches(dura, head, threshold, data, ids, receivers,
                                                              scene, rows, pool)]
            caches.append(tuple(torch.cat(column) for column in zip(*values, strict=True)))
            print('R31_LOCAL_DIRECTION_CACHE', scene, len(rows), flush=True)

    rng = np.random.default_rng(PRIVATE_PANEL_SEED + 88)
    optimizers = {key: torch.optim.AdamW(arm.parameters(), lr=1e-4, weight_decay=1e-4)
                  for key, arm in model.arms.items()}
    for step in range(1, STEPS + 1):
        cache = caches[(step - 1) % len(VIEWS)]
        rows = torch.tensor(rng.choice(len(cache[0]), BATCH, replace=False).tolist(), dtype=torch.long)
        *inputs, reference = (item[rows].to(DEVICE) for item in cache)
        anchor, active = inputs[2], inputs[-1]
        values = {}
        for name, optimizer in optimizers.items():
            arm = model.arms[name]
            optimizer.zero_grad(set_to_none=True)
            proposal = anchor + sum(arm(*inputs))
            objective = loss(frontend, anchor, proposal, reference, active, name)
            objective.backward()
            nn.utils.clip_grad_norm_(arm.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            values[name] = float(objective.detach())
        if step <= 2 or step % 512 == 0:
            print('R31_LOCAL_DIRECTION_UPDATE', step, values, flush=True)
    del caches
    with (root / FIT_FILE).open('xb') as stream:
        torch.save(model.state_dict(), stream)
    model.eval().requires_grad_(False)
    evidence = {}
    with torch.no_grad(), ThreadPoolExecutor(max_workers=6) as pool:
        for scene in (VIEWS[0], VIEWS[1], VIEWS[-1]):
            values = [holdout_metrics(frontend, inputs, reference, model).cpu()
                      for inputs, reference in source_batches(dura, head, threshold, data, ids, receivers,
                                                              scene, retained, pool)]
            moments = torch.cat(values)
            if not moments.isfinite().all():
                raise ValueError('Nonfinite R31 direction holdout')
            evidence[scene] = dict(n=len(moments), mean=moments.mean(0).tolist())
    write(root / 'source-u-holdout.json', dict(metrics=list(HOLDOUT_METRICS), modes=['r31', *ARMS],
          by_scene=evidence, target_reads=0))
    write(root / 'fit.json', dict(status='SOURCE_FROZEN', objective=OBJECTIVE, source_role='U_s',
          source_contract=contract['protocol'], parent=WIENER_SHAPE_RUN, seed=SEED, steps=STEPS,
          physical_packets=panels.size, heldout_packets=len(retained), arms=list(ARMS),
          parameters_per_arm=sum(p.numel() for p in model.arms['direction'].parameters()),
          F_reads=0, TX_reads=0, V_reads=0, target_reads=0))


def frozen_direction(rt, contract):
    root = Path(rt['run_root'])
    if Path(rt['fit_root']) != root.parent / WIENER_SHAPE_RUN:
        raise ValueError('R31 direction requires the registered local shape parent')
    fit_stamp, smoke = (read(root / key) for key in ('fit.json', 'smoke.json'))
    fields = ('status', 'objective', 'source_contract', 'source_role', 'parent', 'steps', 'seed', 'arms')
    expected = ('SOURCE_FROZEN', OBJECTIVE, contract['protocol'], 'U_s', WIENER_SHAPE_RUN, STEPS, SEED, list(ARMS))
    if (tuple(fit_stamp[key] for key in fields) != expected or smoke['status'] != 'PASS'
            or not smoke['R31_zero_edit'] or not smoke['real_source_gradients']
            or any(fit_stamp[key] for key in ('F_reads', 'TX_reads', 'V_reads', 'target_reads'))):
        raise ValueError('Incomplete or incompatible R31 direction fit')
    module = FrozenDirection().to(DEVICE)
    module.load_state_dict(torch.load(root / FIT_FILE, map_location=DEVICE, weights_only=True))
    return module.eval().requires_grad_(False)
