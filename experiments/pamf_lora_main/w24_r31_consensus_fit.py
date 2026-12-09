"""Fit a signal/noise splitter with simulator pairs from legal LoRa source U."""

from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch import nn

from experiments.cric_dura_comparison.io import read, write
from .full_packet_views import source_role
from .w24_observation_anchor_run import (
    DEVICE, R31_TRANSFER_RUNS, SEED, VIEWS, bind_redraw_simulator, dura_model, exact_shape_parent,
    source_contract,
)
from .w24_observation_exact_fit import exact_panels
from .w24_observation_residual import chirp_shape
from .w24_r31_consensus import (
    CONSENSUS_MODES, CONSENSUS_OBJECTIVE, CONSENSUS_PARENT, CONSENSUS_STAGES, SignalNoiseConsensus, consensus_losses,
)
from .w24_r31_native_transfer import native_budget
from .w24_r31_native_transfer_fit import example, frozen_transfer
from .w24_r31_paired_private_fit import draw_pair, pair_batches


FIT_FILE = 'r31-signal-noise-consensus.pt'
STEPS = 4096
FIT_BATCH = 4
METRICS = (*(f'{mode}_w24_mse' for mode in CONSENSUS_MODES),
           *(f'{field}_{stage}' for stage in range(1, CONSENSUS_STAGES + 1)
             for field in ('signal_relative_mse', 'noise_relative_mse', 'preprojection_gap_energy')))


def dual_enabled(rt):
    return rt['r31_native_transfer'] == 'native_consensus_dual'


def nominal_parent(rt, contract):
    parent = Path(rt['consensus_parent'])
    if parent.name != R31_TRANSFER_RUNS[CONSENSUS_PARENT]:
        raise ValueError('Unexpected nominal checkpoint for signal/noise consensus')
    return frozen_transfer(dict(rt, run_root=str(parent), r31_native_transfer=CONSENSUS_PARENT), contract)


class FrozenConsensus(nn.Module):
    def __init__(self, parent, head):
        super().__init__()
        self.parent, self.head = parent, head

    def forward(self, *terms):
        observed, _, anchor, removed, active = terms
        controls = self.parent.parent(*terms)
        base = controls[-2]
        old, radius = native_budget(base, anchor, removed)
        inputs = observed, anchor, base, old, radius, active
        nominal = self.parent.head.details(*inputs)
        outputs, *_ = self.head(inputs, nominal.edit, nominal.origin)
        return (*controls, *(base + edit for edit in outputs))


@torch.no_grad()
def prepare_views(example_fn, nominal_head, primary, reference, redraw):
    columns = []
    for raw in (primary, redraw):
        inputs, exact, feasible, _, _ = example_fn(raw, reference)
        nominal = nominal_head.details(*inputs)
        columns.append((*inputs, exact, feasible, nominal.edit, nominal.origin))
    return tuple(torch.stack(waves, dim=1).cpu() for waves in zip(*columns, strict=True))


def unpack(columns):
    *inputs, exact, feasible, nominal, origin = (column.flatten(0, 1).to(DEVICE) for column in columns)
    return inputs, exact, feasible, nominal, origin


def objective(head, aperture, columns):
    inputs, exact, feasible, nominal, origin = unpack(columns)
    result = head(inputs, nominal, origin)
    return consensus_losses(aperture, inputs, exact, feasible, nominal, origin, result)


def verify_geometry(inputs, nominal, origin, result):
    observed, _, base, old, radius, active = inputs
    outputs, stages, carrier, sigma = result
    torch.testing.assert_close(outputs[0], nominal, atol=0., rtol=0.)
    dose = (nominal - origin).norm(dim=-1)
    for index, edit in enumerate(outputs[1:], start=1):
        if not torch.isfinite(edit).all() or torch.count_nonzero(edit[~active]):
            raise ValueError('Consensus output is nonfinite or modifies a low-noise bypass packet')
        if torch.any((old + edit).norm(dim=-1)[active] > radius[active] + 2e-5):
            raise ValueError('Consensus output exceeds the native packet budget')
        if index < 3:
            torch.testing.assert_close((edit - origin).norm(dim=-1), dose, rtol=5e-4, atol=2e-5)
        torch.testing.assert_close(chirp_shape(edit, base), edit, rtol=1e-4, atol=2e-6)
    innovation = SignalNoiseConsensus.align(observed - (base + nominal), carrier, sigma)
    for stage in stages:
        projected_noise = stage.noise - .5 * stage.gap
        torch.testing.assert_close(stage.projected_signal + projected_noise, innovation, rtol=1e-5, atol=1e-6)


def trainer_stamp(rt, contract, parent):
    return dict(
        objective=CONSENSUS_OBJECTIVE, transfer_arm=rt['r31_native_transfer'],
        source_role='U_s', source_contract=contract['protocol'], nominal_parent=parent,
        stages=CONSENSUS_STAGES, dual_feedback=dual_enabled(rt), views_per_packet=2, seed=SEED,
        F_reads=0, TX_reads=0, V_reads=0, target_reads=0,
    )


def fit(rt):
    root, source = (Path(rt[key]) for key in ('run_root', 'source_root'))
    contract = source_contract(source)
    data, receivers, ids, _ = source_role(source, contract, 'U_s')
    parent = nominal_parent(rt, contract)
    observer, threshold = exact_shape_parent(rt, contract)
    observer.eval().requires_grad_(False)
    dura = dura_model(Path(rt['dura_parent']), contract, DEVICE).eval().requires_grad_(False)
    aperture = parent.parent.aperture.aperture
    example_fn = partial(example, observer, dura, threshold, parent.parent)
    prepare = partial(prepare_views, example_fn, parent.head)
    batches = partial(pair_batches, prepare, data, ids, receivers)
    panels, heldout, _ = exact_panels(receivers, private=True, expand_private=True, private_copies=4)
    bind_redraw_simulator(rt['release_root'])
    stamp = trainer_stamp(rt, contract, Path(rt['consensus_parent']).name)

    torch.manual_seed(SEED)
    head = SignalNoiseConsensus(dual_feedback=dual_enabled(rt)).to(DEVICE)
    with ThreadPoolExecutor(max_workers=6) as pool:
        smoke_rows = panels[-1, :2]
        raw, reference, redraw = draw_pair(VIEWS[-1], (ids[smoke_rows[0]], receivers[smoke_rows[0]], data[smoke_rows[0]]))
        if np.array_equal(raw, redraw) or not np.isfinite(reference).all():
            raise ValueError('Expected distinct real source-U observations at a fixed simulator reference')
        columns = next(batches(VIEWS[-1], smoke_rows, pool))
        inputs, exact, feasible, nominal, origin = unpack(columns)
        with torch.no_grad():
            for view in (slice(0, None, 2), slice(1, None, 2)):
                original = parent.head(*(tensor[view].contiguous() for tensor in inputs))
                torch.testing.assert_close(original, nominal[view], atol=0., rtol=0.)
        result = head(inputs, nominal, origin)
        verify_geometry(inputs, nominal, origin, result)
        if not inputs[-1].any():
            raise ValueError('Real source-U smoke did not exercise the signal/noise split')
        risk, metrics = consensus_losses(aperture, inputs, exact, feasible, nominal, origin, result)
        params = (head.signal.direct.weight, head.noise.mix[-1].weight)
        gradients = torch.autograd.grad(risk, params)
        if not torch.isfinite(metrics).all() or not all(
                torch.isfinite(value).all() and torch.count_nonzero(value) for value in gradients):
            raise ValueError('Source-U smoke needs finite, nonzero gradients in both proximal branches')
        write(root / 'smoke.json', dict(stamp, status='PASS', observations=len(nominal)))
        print('R31_CONSENSUS_REAL_CHECKPOINT_SMOKE PASS', flush=True)
        del result, risk, gradients, metrics

        cache = []
        for scene, rows in zip(VIEWS, panels, strict=True):
            cache.append(tuple(torch.cat(series) for series in zip(*batches(scene, rows, pool), strict=True)))
            print('R31_CONSENSUS_CACHE', scene, len(rows), flush=True)

    optimizer = torch.optim.AdamW(head.parameters(), lr=2e-4, weight_decay=1e-4)
    rng = np.random.default_rng(SEED + 180)
    for step in range(1, STEPS + 1):
        columns = cache[(step - 1) % len(cache)]
        rows = torch.tensor(rng.choice(len(columns[0]), FIT_BATCH, replace=False).tolist(), dtype=torch.long)
        optimizer.zero_grad(set_to_none=True)
        risk, _ = objective(head, aperture, tuple(column[rows] for column in columns))
        risk.backward()
        nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        if step <= 2 or step % 256 == 0:
            print('R31_CONSENSUS_UPDATE', step, float(risk.detach()), flush=True)

    del cache
    with (root / FIT_FILE).open('xb') as stream:
        torch.save(head.state_dict(), stream)
    head.eval().requires_grad_(False)
    evidence = {}
    with torch.no_grad(), ThreadPoolExecutor(max_workers=6) as pool:
        for scene in VIEWS:
            values = []
            for columns in batches(scene, heldout, pool):
                inputs, exact, feasible, nominal, origin = unpack(tuple(column[:, :1] for column in columns))
                result = head(inputs, nominal, origin)
                values.append(consensus_losses(aperture, inputs, exact, feasible, nominal, origin, result,
                                              components=False))
            combined = torch.cat(values)
            if not combined.isfinite().all():
                raise ValueError('Nonfinite held-out source consensus metrics')
            evidence[scene] = dict(n=len(combined), mean=combined.mean(0).tolist())

    write(root / 'source-u-holdout.json', dict(metrics=METRICS, by_scene=evidence, target_reads=0))
    write(root / 'fit.json', dict(stamp, status='SOURCE_FROZEN', steps=STEPS, physical_packets=panels.size,
                                heldout_packets=len(heldout), parameters=sum(p.numel() for p in head.parameters())))


def frozen_consensus(rt, contract):
    root = Path(rt['run_root'])
    parent = nominal_parent(rt, contract)
    stamp = trainer_stamp(rt, contract, Path(rt['consensus_parent']).name)
    for name, expected in (('smoke.json', dict(stamp, status='PASS')),
                           ('fit.json', dict(stamp, status='SOURCE_FROZEN', steps=STEPS))):
        evidence = read(root / name)
        if any(evidence.get(key) != value for key, value in expected.items()):
            raise ValueError('Incomplete or incompatible signal/noise consensus fit')
    head = SignalNoiseConsensus(dual_feedback=dual_enabled(rt)).to(DEVICE)
    head.load_state_dict(torch.load(root / FIT_FILE, map_location=DEVICE, weights_only=True))
    return FrozenConsensus(parent, head).eval().requires_grad_(False)
