"""Test learned analog-intervention directions in the frozen, source-only LoRa audit."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from functools import partial
from pathlib import Path, PurePosixPath

import numpy as np
import torch

if not __package__:
    from experiments import pamf_lora_main

    pamf_lora_main.__path__.append(str(Path(__file__).resolve().parent))
    __package__ = 'experiments.pamf_lora_main'

from experiments.cric_dura_comparison.io import read, tensor, write
from .data import SOURCE, VIEWS
from .full_packet_views import source_role
from .publish import release, release_commit
from .runner import activate
from .w24_factor_audit import trace_components
from .w24_observation_anchor_run import DEVICE, bind_redraw_simulator, source_contract
from .w24_observation_context_audit import score
from .w24_observation_residual import chirp_shape
from .w24_observation_residual_source import dispatch
from .w24_r31_aperture_complement import packet_norm
from .w24_r31_aperture_oracle import classify_edits
from .w24_r31_center_null_oracle import CONTROLS
from .w24_r31_direction_dose_oracle import SCENES, predict_frozen
from .w24_r31_fixed_dose import fixed_dose_teacher
from .w24_r31_intervention_encoder import FAMILIES, InterventionEncoder, intervention, intervention_loss, observed_response
from .w24_r31_native_transfer import native_budget, realize_edit
from .w24_r31_native_transfer_fit import frozen_transfer
from .w24_r31_residual_split_fit import r31_terms
from .w24_r31_sensitive_oracle import (
    ARM, energy, exchange, integrated_rows, orthonormal_rows, project_rows, runtime_config as sensitivity_runtime,
)


RUN = '20261209-diagnostic-lora-dura-r31-intervention-tangent-s2026120773-r01'
SEED = 2026120931
NAMESPACE = 'source-u-loRa-intervention'
TRAIN_PER_RX = 160
HOLD_PER_RX = 32
FIT_BATCH = 16
STEPS = 2048
TRAIN_VIEWS = (VIEWS[1], VIEWS[-1])
FIT_FILE = 'intervention-encoder.pt'
MODES = (*CONTROLS, 'spectral_parent', 'spectral_original', 'fixed_direction', 'equal_dose_exact',
         'learned_sensitive', 'learned_orthogonal', 'initial_sensitive', 'initial_orthogonal')
DIAGNOSTICS = ('active_fraction', 'exact_energy', 'learned_rank', 'learned_exact_energy',
               'initial_rank', 'initial_exact_energy')


def source_partitions(receivers):
    rng = np.random.default_rng(SEED)
    partitions = [rng.permutation(np.flatnonzero(receivers == receiver)) for receiver in SOURCE]
    count = TRAIN_PER_RX + HOLD_PER_RX
    if any(len(rows) < count for rows in partitions):
        raise ValueError('A registered source receiver has too few unlabeled packets')
    train = np.concatenate([rows[:TRAIN_PER_RX] for rows in partitions])
    hold = np.concatenate([rows[TRAIN_PER_RX:count] for rows in partitions])
    return train, hold


def paired_interventions(scene, item):
    from leo_practical.channel import stable_seed

    physical, receiver, original = item
    seed = stable_seed(SEED, scene, receiver, str(physical), 'source-analog-intervention')
    coefficients = np.random.default_rng(seed).uniform(-1., 1., size=len(FAMILIES)).astype(np.float32)
    delta = intervention(original, coefficients)
    raw, clean, _, other, propagated = trace_components(original, scene, receiver, physical, NAMESPACE,
                                                       redraw=1, source_delta=delta)
    factual = np.asarray((clean, raw, other), dtype=np.complex64)
    return np.stack((factual, factual + propagated), axis=1), coefficients


def collect(scene, rows, data, physical, receivers, workers):
    values = workers.map(partial(paired_interventions, scene), ((physical[i], receivers[i], data[i]) for i in rows))
    pairs, labels = zip(*values, strict=True)
    return iq_tensor(np.stack(pairs)), tensor(np.stack(labels))


def iq_tensor(values, device='cpu'):
    packed = np.ascontiguousarray(values, dtype=np.complex64).view(np.float32)
    return tensor(packed, device).view(torch.complex64)


def encoder_initial():
    torch.manual_seed(SEED)
    return InterventionEncoder().to(DEVICE)


@torch.no_grad()
def heldout(encoder, examples):
    waves, labels = examples
    response = torch.cat([observed_response(encoder, batch.to(DEVICE)).cpu() for batch in waves.split(FIT_BATCH)])
    expected = labels[:, None].expand_as(response)
    error = (response - expected).square().mean(dim=(0, 2))
    magnitude = expected.abs() > .15
    correct = (response * expected > 0.) & magnitude
    sign = correct.sum(dim=(0, 2)) / magnitude.sum(dim=(0, 2)).clamp_min(1)
    if not response.isfinite().all():
        raise ValueError('Nonfinite source intervention response')
    return dict(n=len(waves), mse=error.tolist(), sign_accuracy=sign.tolist())


def fit(rt):
    activate(rt)
    bind_redraw_simulator(rt['release_root'])
    root, source = (Path(rt[name]) for name in ('run_root', 'source_root'))
    contract = source_contract(source)
    data, receivers, physical, _ = source_role(source, contract, 'U_s')
    train, hold = source_partitions(receivers)
    model = encoder_initial()
    initial = deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    first = train[0]
    example, coefficients = paired_interventions(TRAIN_VIEWS[-1], (physical[first], receivers[first], data[first]))
    if (not np.isfinite(example).all() or np.array_equal(example[1, 0], example[2, 0])
            or not np.allclose(example[:, 1] - example[:, 0], example[0, 1] - example[0, 0], atol=8e-7, rtol=3e-5)):
        raise ValueError('Intervention smoke requires one shared signal change and effectively independent noise')
    response = observed_response(model, iq_tensor(example[None], DEVICE))
    loss = intervention_loss(response, tensor(coefficients[None], DEVICE))
    gradient, = torch.autograd.grad(loss, model.readout[-1].weight)
    if not gradient.isfinite().all() or not gradient.abs().any():
        raise ValueError('No finite response gradient on a real source packet')
    write(root / 'fit-probe-smoke.json', dict(status='PASS', source_role='U_s', target_reads=0, F_reads=0))
    print('R31_INTERVENTION_FIT_SMOKE PASS', flush=True)
    with ThreadPoolExecutor(max_workers=6) as pool:
        cache = []
        for scene in TRAIN_VIEWS:
            cache.append(collect(scene, train, data, physical, receivers, pool))
            print('R31_INTERVENTION_CACHE', scene, len(train), flush=True)

        rng = np.random.default_rng(SEED + 1)
        for step in range(1, STEPS + 1):
            waves, labels = cache[(step - 1) % len(cache)]
            indices = torch.tensor(rng.choice(len(waves), FIT_BATCH, replace=False).tolist(), dtype=torch.long)
            optimizer.zero_grad(set_to_none=True)
            response = observed_response(model, waves[indices].to(DEVICE))
            loss = intervention_loss(response, labels[indices].to(DEVICE))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            if step in (1, 2) or step % 512 == 0:
                print('R31_INTERVENTION_UPDATE', step, float(loss.detach()), flush=True)
        del cache
        model.eval().requires_grad_(False)
        hold_stats = {}
        for scene in TRAIN_VIEWS:
            check = collect(scene, hold, data, physical, receivers, pool)
            hold_stats[scene] = dict(initial=heldout(initial, check), trained=heldout(model, check))

    with (root / FIT_FILE).open('xb') as file:
        torch.save(model.state_dict(), file)
    write(root / 'fit.json', dict(status='SOURCE_FROZEN', source_contract=contract['protocol'], source_role='U_s',
         seed=SEED, steps=STEPS, train_packets=len(train), holdout_packets=len(hold), train_views=list(TRAIN_VIEWS),
         interventions=list(FAMILIES), parameters=sum(p.numel() for p in model.parameters()), statistics=hold_stats,
         TX_reads=0, F_reads=0, V_reads=0, target_reads=0))


def frozen_encoders(root, contract):
    stamp, smoke = (read(root / name) for name in ('fit.json', 'fit-probe-smoke.json'))
    expected = dict(status='SOURCE_FROZEN', source_contract=contract['protocol'], source_role='U_s',
                    seed=SEED, steps=STEPS, train_packets=TRAIN_PER_RX * len(SOURCE),
                    holdout_packets=HOLD_PER_RX * len(SOURCE), train_views=list(TRAIN_VIEWS),
                    interventions=list(FAMILIES), TX_reads=0, F_reads=0, V_reads=0, target_reads=0)
    if any(stamp[key] != value for key, value in expected.items()) or smoke['status'] != 'PASS':
        raise ValueError('Bad source-only intervention encoder provenance')
    initial = encoder_initial().eval().requires_grad_(False)
    trained = deepcopy(initial)
    trained.load_state_dict(torch.load(root / FIT_FILE, map_location=DEVICE, weights_only=True))
    return trained, initial


@torch.no_grad()
def evaluate(head, dura, reader, threshold, parent, raw, reference, *, fixed, encoders):
    terms, scale = r31_terms(dura, head, threshold, raw)
    observed, _, anchor, removed, active = terms
    controls = parent(*terms)
    base = controls[-2]
    old, radius = native_budget(base, anchor, removed)
    inputs = observed, anchor, base, old, radius, active
    output = fixed.details(*inputs)
    origin = output.origin
    teacher = realize_edit(reference / scale - base, base, old, radius, active)
    exact = fixed_dose_teacher(output, inputs, teacher)
    learned, precise = output.edit - origin, exact - origin
    start = base + origin
    cap = .5 * packet_norm(removed)
    edits = [origin, output.previous, output.edit, exact]
    geometry = [active.float(), energy(precise)]
    for model in encoders:
        if active.any():
            gradients = integrated_rows(start, base + exact, model)
            rows = orthonormal_rows(chirp_shape(gradients, base[:, None].expand_as(gradients))) * active[:, None, None]
        else:
            rows = torch.zeros_like(base[:, None].expand(-1, len(FAMILIES), -1))
        for donor, remainder in ((precise, learned), (learned, precise)):
            swapped = exchange(rows, donor, remainder, old + origin, radius)
            if (not swapped.isfinite().all() or (packet_norm(swapped) - packet_norm(learned)).abs().max() > 2e-5
                    or (packet_norm(start + swapped - anchor) - cap).max() > 2e-5
                    or packet_norm(project_rows(rows, swapped - donor)).max() > 2e-5):
                raise ValueError('Intervention direction swap exceeded a native constraint')
            edits.append(origin + swapped)
        geometry.extend(((rows.abs().square().sum(-1) > .5).sum(-1), energy(project_rows(rows, precise))))
    points = (anchor, *controls[-3:], *(base + edit for edit in edits))
    decisions, errors = classify_edits(reader, raw, reference, active, scale, points, MODES)
    return decisions, errors, np.asarray(torch.stack(geometry, dim=1).tolist(), dtype=np.float64)


def runtime_config(context, commit):
    rt = sensitivity_runtime(context, commit)
    project = PurePosixPath(rt['project'])
    rt.update(run_id=RUN, runner=f'{__package__}.w24_r31_intervention_oracle', run_root=str(project / 'runs' / RUN),
              release_root=str(project / 'releases' / f'{RUN}-release'), allowed_gpus=[3])
    return rt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('publish', 'dispatch', 'fit-probe', 'predict-audit', 'score-audit'))
    parser.add_argument('runtime', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--ssh-config', type=Path)
    args = parser.parse_args()
    rt = read(args.runtime)
    if args.phase == 'publish':
        release(Path.cwd(), args.output, runtime_config(rt, release_commit(Path.cwd())), args.ssh_config)
    elif args.phase == 'dispatch':
        dispatch(args.runtime, rt, worker_module=rt['runner'], worker_file=__file__,
                 phases=('fit-probe', 'predict-audit', 'score-audit'))
    elif args.phase == 'fit-probe':
        fit(rt)
    elif args.phase == 'predict-audit':
        contract = source_contract(Path(rt['source_root']))
        fixed = frozen_transfer(dict(rt, run_root=rt['fixed_checkpoint'], r31_native_transfer=ARM), contract).head
        models = frozen_encoders(Path(rt['run_root']), contract)
        predict_frozen(rt, partial(evaluate, fixed=fixed, encoders=models), SCENES, CONTROLS, MODES,
                       native_evidence=False, label='R31_INTERVENTION_ORACLE', diagnostic_metrics=DIAGNOSTICS)
    else:
        score(rt, scenes=SCENES, modes=MODES, reference='fixed_direction')


if __name__ == '__main__':
    main()
