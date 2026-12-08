"""Fit the R31 same-chirp context prior and its full-observation control."""

from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments.cric_dura_comparison.io import read, write
from .full_packet_views import source_role
from .w24_observation_anchor_run import (
    BATCH, DEVICE, SEED, VIEWS, WIENER_SHAPE_RUN, as_iq, components, dura_model, exact_shape_parent,
    source_contract, source_tools,
)
from .w24_observation_exact_fit import PRIVATE_PANEL_SEED, exact_panels
from .w24_r31_context_prior import ContextPrior
from .w24_r31_residual_split_fit import error, r31_terms


NAMESPACE = 'lora-r31-context-prior-v1'
OBJECTIVE = 'r31_same_chirp_context_signal_prior_v1'
TRAIN_STEPS = 2560
ARMS = ('full', 'masked')
FIT_FILE = 'r31-context-prior.pt'
HOLDOUT_MODES = ('r31_error', 'full_error', 'masked_error', 'full_direction_cos', 'masked_direction_cos')


class FrozenContextPrior(nn.Module):
    def __init__(self):
        super().__init__()
        self.arms = nn.ModuleDict({name: ContextPrior(masked=name == 'masked') for name in ARMS})

    def forward(self, *inputs):
        return tuple(arm(*inputs)[0] for arm in self.arms.values())


def loss(frontend, inputs, outputs, reference):
    restored, prior, variance = outputs
    anchor = inputs[2]
    scale = error(frontend, anchor, reference).clamp_min(1e-5)
    restoration = error(frontend, restored, reference) / scale
    prediction = error(frontend, prior, reference) / error(frontend, inputs[0], reference).clamp_min(1e-5)
    observed_error = (prior.detach() - reference).abs().square().clamp_min(1e-8)
    calibration = F.smooth_l1_loss(variance.log(), observed_error.log(), reduction='none').mean(-1)
    return (restoration + inputs[-1] * (.15 * prediction + .02 * calibration)).mean()


@torch.no_grad()
def heldout(frontend, inputs, reference, module):
    anchor = inputs[2]
    estimates = module(*inputs)
    truth = frontend.aperture(reference - anchor).flatten(1)
    errors = [error(frontend, wave, reference) for wave in (anchor, *estimates)]
    for estimate in estimates:
        direction = frontend.aperture(estimate - anchor).flatten(1)
        numerator = (direction.conj() * truth).real.sum(-1)
        denominator = (direction.norm(dim=-1) * truth.norm(dim=-1)).clamp_min(1e-12)
        errors.append(numerator / denominator)
    return torch.stack(errors, dim=-1)


def source_batches(dura, head, threshold, data, ids, receivers, scene, rows, workers, *, namespace=NAMESPACE):
    tasks = ((ids[i], receivers[i], data[i]) for i in rows)
    stream = workers.map(partial(components, namespace, scene), tasks)
    for start in range(0, len(rows), BATCH):
        batch = [next(stream) for _ in range(min(BATCH, len(rows) - start))]
        raw, exact = (as_iq(np.stack(column)) for column in zip(*batch, strict=True))
        inputs, scale = r31_terms(dura, head, threshold, raw)
        yield inputs, exact / scale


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
    module = FrozenContextPrior().to(DEVICE)
    module.arms['masked'].load_state_dict(module.arms['full'].state_dict())

    row = panels[-1, 0]
    raw, exact = (as_iq(wave[None]) for wave in components(NAMESPACE, VIEWS[-1], (ids[row], receivers[row], data[row])))
    inputs, scale = r31_terms(dura, head, threshold, raw)
    initial = module.arms['masked'](*inputs)
    objective = loss(frontend, inputs, initial, exact / scale)
    gradient, = torch.autograd.grad(objective, (module.arms['masked'].field.output.weight,))
    inactive = (*inputs[:-1], torch.zeros_like(inputs[-1]))
    if (not all(item.isfinite().all() for item in initial) or not gradient.isfinite().all()
            or not gradient.abs().any() or any(not torch.equal(wave, inputs[2]) for wave in module(*inactive))):
        raise ValueError('Context prior needs finite real-source gradients and a bitwise R31 bypass')
    write(root / 'smoke.json', dict(status='PASS', source_role='U_s', R31_bypass=True,
          context_gradient=True, F_reads=0, target_reads=0))
    print('R31_CONTEXT_PRIOR_SMOKE PASS', flush=True)

    cached = []
    with ThreadPoolExecutor(max_workers=6) as workers:
        for scene, rows in zip(VIEWS, panels, strict=True):
            values = [tuple(item.cpu() for item in (*inputs, reference))
                      for inputs, reference in source_batches(dura, head, threshold, data, ids, receivers,
                                                              scene, rows, workers)]
            cached.append(tuple(torch.cat(column) for column in zip(*values, strict=True)))
            print('R31_CONTEXT_PRIOR_CACHE', scene, len(rows), flush=True)
    rng = np.random.default_rng(PRIVATE_PANEL_SEED + 86)
    optimizers = {key: torch.optim.AdamW(arm.parameters(), lr=1e-4, weight_decay=1e-4)
                  for key, arm in module.arms.items()}
    for step in range(1, TRAIN_STEPS + 1):
        data_columns = cached[(step - 1) % len(VIEWS)]
        rows = torch.tensor(rng.choice(len(data_columns[0]), BATCH, replace=False).tolist(), dtype=torch.long)
        *inputs, reference = (item[rows].to(DEVICE) for item in data_columns)
        observed_loss = {}
        for key, optimizer in optimizers.items():
            arm = module.arms[key]
            optimizer.zero_grad(set_to_none=True)
            objective = loss(frontend, inputs, arm(*inputs), reference)
            objective.backward()
            nn.utils.clip_grad_norm_(arm.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            observed_loss[key] = float(objective.detach())
        if step <= 2 or step % 512 == 0:
            print('R31_CONTEXT_PRIOR_UPDATE', step, observed_loss, flush=True)
    del cached
    with (root / FIT_FILE).open('xb') as stream:
        torch.save(module.state_dict(), stream)
    module.eval().requires_grad_(False)
    evidence = {}
    with ThreadPoolExecutor(max_workers=6) as workers:
        for scene in (VIEWS[0], VIEWS[1], VIEWS[-1]):
            values = [heldout(frontend, inputs, reference, module).cpu()
                      for inputs, reference in source_batches(dura, head, threshold, data, ids, receivers,
                                                              scene, retained, workers)]
            tensor = torch.cat(values)
            if not tensor.isfinite().all():
                raise ValueError('Nonfinite source U context holdout')
            evidence[scene] = dict(n=len(tensor), mean=tensor.mean(0).tolist())
    write(root / 'source-u-holdout.json', dict(metrics=list(HOLDOUT_MODES), by_scene=evidence, target_reads=0))
    write(root / 'fit.json', dict(status='SOURCE_FROZEN', objective=OBJECTIVE, source_role='U_s',
          source_contract=contract['protocol'], parent=WIENER_SHAPE_RUN, seed=SEED, steps=TRAIN_STEPS,
          physical_packets=panels.size, heldout_packets=len(retained), arms=list(ARMS),
          parameters_per_arm=sum(p.numel() for p in module.arms['masked'].parameters()),
          F_reads=0, TX_reads=0, V_reads=0, target_reads=0))


def frozen_prior(rt, contract):
    root = Path(rt['run_root'])
    if Path(rt['fit_root']) != root.parent / WIENER_SHAPE_RUN:
        raise ValueError('Context prior requires the registered R31 checkpoint')
    record, smoke = (read(root / name) for name in ('fit.json', 'smoke.json'))
    fields = ('status', 'objective', 'source_role', 'source_contract', 'parent', 'seed', 'steps', 'arms')
    expected = ('SOURCE_FROZEN', OBJECTIVE, 'U_s', contract['protocol'], WIENER_SHAPE_RUN, SEED, TRAIN_STEPS,
                list(ARMS))
    if (tuple(record[key] for key in fields) != expected or smoke['status'] != 'PASS'
            or not all(smoke[key] for key in ('R31_bypass', 'context_gradient'))
            or any(record[key] for key in ('F_reads', 'TX_reads', 'V_reads', 'target_reads'))):
        raise ValueError('Invalid frozen context prior provenance')
    module = FrozenContextPrior().to(DEVICE)
    module.load_state_dict(torch.load(root / FIT_FILE, map_location=DEVICE, weights_only=True))
    return module.eval().requires_grad_(False)
