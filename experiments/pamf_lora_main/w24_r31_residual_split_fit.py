"""Train matched R31 residual heads with and without fixed-channel decomposition."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch import nn

from experiments.cric_dura_comparison.io import read, write
from .data import SOURCE
from .full_packet_views import source_role
from .w24_factor_audit import trace_components
from .w24_observation_anchor_run import (
    BATCH, DEVICE, DURA_RUN, SEED, VIEWS, WIENER_SHAPE_RUN, as_iq, bind_redraw_simulator,
    components, dura_model, exact_shape_parent, source_contract, source_tools,
)
from .w24_observation_exact_fit import PRIVATE_PANEL_SEED, exact_panels
from .w24_observation_residual import (
    anchored_unroll, keep_low_noise, observation_context, offband_power, phase_preserving_projection,
)
from .w24_r31_residual_split import BiasInnovationResidual, constrain_parts, split_target
from .w24_solver_amplitude_fit import readout_error


NAMESPACE = 'lora-r31-bias-innovation-v1'
DRAWS = 6
STEPS = 2048
PER_SCENE = 240
ARMS = ('total', 'split')
FIT_FILE = 'solver-r31-residual-split.pt'
OBJECTIVE = 'r31_source_fixed_channel_repeatable_innovation_v1'
METRICS = ('r31_error', 'total_control_error', 'stable_only_error', 'split_total_error',
           'stable_component_error', 'innovation_component_error')


class FrozenResidualSplit(nn.Module):
    def __init__(self, arms):
        super().__init__()
        self.arms = arms

    def forward(self, *inputs):
        anchor = inputs[2]
        control = (anchor + sum(self.arms['total'](*inputs)),) if 'total' in self.arms else ()
        stable, innovation = self.arms['split'](*inputs)
        return (*control, anchor + stable, anchor + stable + innovation)


@torch.no_grad()
def r31_terms(dura, head, threshold, raw):
    scale, observed, iq, coarse, action, variance, predicted = observation_context(dura, raw)
    active = offband_power(observed) > threshold
    removed = head(observed, predicted)
    measured = observed - removed
    proposed = anchored_unroll(dura, iq, coarse, action, variance, measured, removed,
                                projection=phase_preserving_projection)
    anchor = keep_low_noise(observed, proposed, active)
    return (observed, measured, anchor, removed, active), scale


def source_views(scene, packet):
    if scene == 'clean':
        return packet[2], packet[2]
    primary, exact, _, *redrawn = trace_components(packet[2], scene, packet[1], packet[0], NAMESPACE, redraw=DRAWS)
    return primary, exact, *redrawn


def batches(data, ids, rx, scene, rows, workers):
    stream = workers.map(partial(source_views, scene), ((ids[i], rx[i], data[i]) for i in rows))
    for i in range(0, len(rows), BATCH):
        batch = [next(stream) for _ in range(min(BATCH, len(rows) - i))]
        yield tuple(as_iq(np.stack(waves)) for waves in zip(*batch, strict=True))


@torch.no_grad()
def examples(dura, head, threshold, raw, exact, *draws):
    inputs, scale = r31_terms(dura, head, threshold, raw)
    _, _, anchor, removed, active = inputs
    reference = exact / scale
    replays = []
    for draw in draws:
        redraw_inputs, redraw_scale = r31_terms(dura, head, threshold, draw)
        replays.append(keep_low_noise(draw, redraw_inputs[2] * redraw_scale, redraw_inputs[-1]) / scale)
    repeats = torch.stack(replays) if replays else anchor.unsqueeze(0)
    stable, innovation = split_target(reference, reference - anchor, repeats)
    stable_power = stable.abs().square().mean(-1)
    redraw_variance = (repeats - repeats.mean(0)).abs().square().mean((0, -1))
    # Population variance divided by n-1 estimates the variance of the replay mean.
    variance_of_mean = redraw_variance / max(len(replays) - 1, 1)
    stable_power = (stable_power - variance_of_mean).clamp_min(0.)
    reliability = stable_power / (stable_power + variance_of_mean).clamp_min(1e-12)
    stable, innovation = constrain_parts(stable, innovation, anchor, removed, active)
    return inputs, reference, stable, innovation, reliability


def error(frontend, estimate, target):
    native = (estimate - target).abs().square().mean(-1)
    return .25 * native + .75 * readout_error(frontend, estimate, target)


def loss(frontend, inputs, reference, outputs, stable, innovation, *, split_weight):
    anchor = inputs[2]
    total = anchor + outputs[0] + outputs[1]
    scale = error(frontend, anchor, reference).clamp_min(1e-5)
    primary = error(frontend, total, reference) / scale
    if split_weight is not None:
        stable_error = error(frontend, outputs[0], stable) / scale
        innovation_error = error(frontend, outputs[1], innovation) / scale
        primary = (1. - split_weight) * primary + .5 * split_weight * (stable_error + innovation_error)
    return primary.mean()


def fit(rt):
    root, source = (Path(rt[key]) for key in ('run_root', 'source_root'))
    contract = source_contract(source)
    data, rx, ids, _ = source_role(source, contract, 'U_s')
    head, threshold = exact_shape_parent(rt, contract)
    head.requires_grad_(False)
    dura = dura_model(Path(rt['dura_parent']), contract, DEVICE).eval().requires_grad_(False)
    frontend, _ = source_tools(rt, DEVICE)
    frontend.requires_grad_(False)
    panels, holdout, _ = exact_panels(rx, private=True)
    receivers = len(SOURCE)
    panels = panels.reshape(len(VIEWS), receivers, -1)[:, :, :PER_SCENE // receivers].reshape(len(VIEWS), PER_SCENE)
    reliability_arm = rt.get('r31_reliability', False)
    arm_names = ('split',) if reliability_arm else ARMS
    torch.manual_seed(SEED)
    prototype = BiasInnovationResidual().to(DEVICE)
    arms = nn.ModuleDict({name: deepcopy(prototype) for name in arm_names})
    row = panels[-1, 0]
    packet = ids[row], rx[row], data[row]
    original, clean = components(NAMESPACE, VIEWS[-1], packet)
    bind_redraw_simulator(rt['release_root'])
    replay = source_views(VIEWS[-1], packet)
    inputs, reference, stable, innovation, reliability = examples(dura, head, threshold,
                                                                   *(as_iq(wave[None]) for wave in replay))
    output = arms['split'](*inputs)
    gradient = torch.autograd.grad(loss(frontend, inputs, reference, output, stable, innovation,
                                        split_weight=.5 * reliability if reliability_arm else .5),
                                   (arms['split'].shared.output.weight, arms['split'].local.output.weight))
    if (not np.array_equal(original, replay[0]) or not np.array_equal(clean, replay[1].astype(np.complex64))
            or any(np.array_equal(replay[0], draw) for draw in replay[2:])
            or any(torch.count_nonzero(edit) for edit in output)
            or any(not value.isfinite().all() or not value.abs().any() for value in gradient)):
        raise ValueError('R31 split needs exact primary parity, independent redraws and both loss gradients')
    write(root / 'smoke.json', dict(status='PASS', source_role='U_s', R31_zero_edit=True,
          redraws=DRAWS, both_gradients=True, F_reads=0, target_reads=0))
    print('OBSERVATION_R31_SPLIT_SMOKE PASS', flush=True)
    cached = []
    with ThreadPoolExecutor(max_workers=6) as workers:
        for scene, rows in zip(VIEWS, panels, strict=True):
            values = []
            for raw, exact, *draws in batches(data, ids, rx, scene, rows, workers):
                feat, reference, stable, innovation, reliability = examples(dura, head, threshold, raw, exact, *draws)
                values.append(tuple(x.cpu() for x in (*feat, reference, stable, innovation, reliability)))
            cached.append(tuple(torch.cat(x) for x in zip(*values, strict=True)))
            print('OBSERVATION_R31_SPLIT_CACHE', scene, len(rows), flush=True)

    rng = np.random.default_rng(PRIVATE_PANEL_SEED + 83)
    optimizers = {key: torch.optim.AdamW(module.parameters(), lr=1e-4, weight_decay=1e-4)
                  for key, module in arms.items()}
    for step in range(1, STEPS + 1):
        cache = cached[(step - 1) % len(VIEWS)]
        indices = torch.tensor(rng.choice(PER_SCENE, BATCH, replace=False).tolist(), dtype=torch.long)
        *inputs, reference, stable, innovation, reliability = (x[indices].to(DEVICE) for x in cache)
        losses = {}
        for key, optimizer in optimizers.items():
            optimizer.zero_grad(set_to_none=True)
            weight = (.5 * reliability if reliability_arm else .5) if key == 'split' else None
            value = loss(frontend, inputs, reference, arms[key](*inputs), stable, innovation, split_weight=weight)
            value.backward()
            nn.utils.clip_grad_norm_(arms[key].parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            losses[key] = float(value.detach())
        if step <= 2 or step % 512 == 0:
            print('OBSERVATION_R31_SPLIT_UPDATE', step, losses, flush=True)
    del cached
    with (root / FIT_FILE).open('xb') as stream:
        torch.save(arms.state_dict(), stream)
    frozen = FrozenResidualSplit(arms).eval().requires_grad_(False)
    evidence = {}
    with torch.no_grad(), ThreadPoolExecutor(max_workers=6) as workers:
        for scene in (VIEWS[0], VIEWS[1], VIEWS[-1]):
            samples = []
            for raw, exact, *draws in batches(data, ids, rx, scene, holdout, workers):
                inputs, reference, stable, innovation, _ = examples(dura, head, threshold, raw, exact, *draws)
                modes = (inputs[2], *frozen(*inputs))
                estimates = frozen.arms['split'](*inputs)
                values = tuple(error(frontend, item, reference) for item in modes)
                values += (error(frontend, estimates[0], stable), error(frontend, estimates[1], innovation))
                samples.extend(torch.stack(values, dim=1).tolist())
            evidence[scene] = dict(n=len(samples), mean=np.asarray(samples).mean(0).tolist())
    fields = (METRICS[0], *METRICS[2:]) if reliability_arm else METRICS
    write(root / 'source-u-holdout.json', dict(metrics=list(fields), by_scene=evidence, target_reads=0))
    write(root / 'fit.json', dict(status='SOURCE_FROZEN', objective=OBJECTIVE, source_role='U_s',
          source_contract=contract['protocol'], parent=WIENER_SHAPE_RUN, seed=SEED, steps=STEPS,
          physical_packets=panels.size, heldout_packets=len(holdout), redraws=DRAWS, reliability_arm=reliability_arm,
          parameters_per_arm=sum(p.numel() for p in prototype.parameters()), F_reads=0, TX_reads=0, V_reads=0,
          target_reads=0))


def frozen_split(rt, contract):
    root = Path(rt['run_root'])
    if Path(rt['fit_root']) != root.parent / WIENER_SHAPE_RUN:
        raise ValueError('Residual split requires the registered R31 checkpoint')
    fit, smoke = read(root / 'fit.json'), read(root / 'smoke.json')
    reliability_arm = rt.get('r31_reliability', False)
    fields = ('status', 'objective', 'source_role', 'source_contract', 'parent', 'seed', 'steps', 'redraws',
              'reliability_arm')
    expected = ('SOURCE_FROZEN', OBJECTIVE, 'U_s', contract['protocol'], WIENER_SHAPE_RUN, SEED, STEPS, DRAWS,
                reliability_arm)
    if (tuple(fit[key] for key in fields) != expected
            or any(fit[key] for key in ('F_reads', 'TX_reads', 'V_reads', 'target_reads'))
            or smoke['status'] != 'PASS' or not all(smoke[key] for key in ('R31_zero_edit', 'both_gradients'))):
        raise ValueError('Invalid frozen R31 split provenance')
    arm_names = ('split',) if reliability_arm else ARMS
    arms = nn.ModuleDict({key: BiasInnovationResidual() for key in arm_names}).to(DEVICE)
    arms.load_state_dict(torch.load(root / FIT_FILE, map_location=DEVICE, weights_only=True))
    return FrozenResidualSplit(arms).eval().requires_grad_(False)
