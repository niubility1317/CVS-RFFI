"""Train one additive observation module and score a frozen LoRa source panel."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys

import numpy as np
import torch

if not __package__:
    from experiments import pamf_lora_main

    pamf_lora_main.__path__.append(str(Path(__file__).resolve().parent))
    __package__ = 'experiments.pamf_lora_main'

from experiments.cric_dura_comparison.io import read, tensor, write
from experiments.pamf_restoration.models import complex_iq

from .full_packet_views import native, source_contract, source_role
from .runner import activate, available
from .w24_factor_audit import AUG_RUN, load_classifier, panel, score_source, trace_components
from .w24_native_full import DATA_RUN, SOURCE, VIEWS, W24_RUN, classify_aperture
from .w24_native_training import DURA_RUN, dura_model
from .w24_observed_dose import WAVEFORM_NAMESPACE
from .w24_observation_residual import ObservationResidual, observation_context, restore_with_residual
from .w24_wide_transfer import received_aperture


TRAIN_NAMESPACE = '20261207-phase1-lora-dura-observation-residual-s2026120773-r01'
RUN = TRAIN_NAMESPACE.removesuffix('r01') + 'r02'
SEED, STEPS, BATCH, PER_VIEW = 2026120773, 640, 8, 120
FIRST_NOISY_UPDATE = VIEWS.index('practical_high') + 1
DEVICE = 'cuda:0'
MODES = ('direct', 'raw_r17', 'noise_only', 'residual_r17', 'exact_noise', 'exact_noise_r17')
CONTRASTS = tuple(
    (name, ref)
    for name, ref in (
        ('residual_r17', 'raw_r17'), ('residual_r17', 'direct'), ('residual_r17', 'noise_only'),
        ('exact_noise_r17', 'exact_noise'), ('exact_noise_r17', 'raw_r17'),
    )
)


def as_iq(values):
    return tensor(np.ascontiguousarray(values, dtype=np.complex64).view(np.float32), DEVICE).view(torch.complex64)


def components(namespace, scene, packet):
    row, rx, raw = packet
    if scene == 'clean':
        return raw, raw
    received, noiseless, _ = trace_components(raw, scene, rx, row, namespace)
    return received, noiseless.astype(np.complex64)


def select_training_panel(rx):
    rng = np.random.default_rng(SEED)
    by_rx = np.stack([rng.choice(np.flatnonzero(rx == name), len(VIEWS) * (PER_VIEW // len(SOURCE)),
                                 replace=False) for name in SOURCE])
    return by_rx.reshape(len(SOURCE), len(VIEWS), -1).transpose(1, 0, 2).reshape(len(VIEWS), PER_VIEW)


def fit(rt):
    root, source = (Path(rt[key]) for key in ('run_root', 'source_root'))
    contract = source_contract(source)
    parent = dura_model(Path(rt['dura_parent']), contract, DEVICE).eval().requires_grad_(False)
    data, rx, ids, _ = source_role(source, contract, 'U_s')
    smoke_row = (ids[0], rx[0], data[0])
    observed, _ = components(TRAIN_NAMESPACE, VIEWS[-1], smoke_row)
    raw = as_iq(observed[None])
    torch.manual_seed(SEED)
    head = ObservationResidual().to(DEVICE)
    with torch.no_grad():
        original = parent(raw)
        disabled = restore_with_residual(parent, head, raw)
        if not torch.isfinite(original).all() or not torch.equal(original, disabled):
            raise ValueError('Real source checkpoint and zero residual did not reproduce original R17')
    write(root / 'smoke.json', dict(status='PASS', source_role='U_s', parent=DURA_RUN,
                                    zero_residual_parity=True, target_reads=0, F_reads=0))
    print('OBSERVATION_RESIDUAL_SMOKE PASS', flush=True)

    panels = select_training_panel(rx)
    observed, noiseless = [], []
    with ThreadPoolExecutor(max_workers=6) as pool:
        for scene, rows in zip(VIEWS, panels, strict=True):
            jobs = ((ids[i], rx[i], data[i]) for i in rows)
            values, references = zip(*pool.map(partial(components, TRAIN_NAMESPACE, scene), jobs), strict=True)
            observed.extend(values)
            noiseless.extend(references)
            print('OBSERVATION_RESIDUAL_PAIRS', scene, len(rows), flush=True)

    # Parent features are fixed. Cache each training input and its clean/noisy difference once.
    features, targets = [], []
    with torch.no_grad():
        for start in range(0, len(observed), BATCH):
            raw = as_iq(np.stack(observed[start:start + BATCH]))
            clean = as_iq(np.stack(noiseless[start:start + BATCH]))
            scale, y, *_, predicted = observation_context(parent, raw)
            features.append((y, predicted))
            targets.append((raw - clean) / scale)
    y, predicted = (torch.cat(values) for values in zip(*features, strict=True))
    target = torch.cat(targets)
    sampler = np.random.default_rng(SEED + 1)
    optimizer = torch.optim.AdamW(head.parameters(), lr=3e-4, weight_decay=1e-4)
    for step in range(1, STEPS + 1):
        view = (step - 1) % len(VIEWS)
        indices = sampler.choice(PER_VIEW, BATCH, replace=False) + view * PER_VIEW
        indices = tensor(indices.astype(np.int64, copy=False), DEVICE)
        noise = head(y[indices], predicted[indices])
        reference = target[indices]
        energy = reference.abs().square().mean(-1).clamp_min(0.05)
        loss = ((noise - reference).abs().square().mean(-1) / energy).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0, error_if_nonfinite=True)
        # The zero-initialized head exactly fits the first clean batch.
        if step == FIRST_NOISY_UPDATE and not grad > 0:
            raise ValueError('Additive observation loss produced no gradient')
        optimizer.step()
        if step <= FIRST_NOISY_UPDATE or step % 80 == 0:
            print('OBSERVATION_RESIDUAL_UPDATE', step, float(loss.detach()), flush=True)
    with (root / 'observation-residual.pt').open('xb') as stream:
        torch.save(head.state_dict(), stream)
    write(root / 'fit.json', dict(status='SOURCE_FROZEN', seed=SEED, steps=STEPS,
          source_role='U_s', physical_packets=int(panels.size), packets_per_view=PER_VIEW,
          parameters=sum(p.numel() for p in head.parameters()), target_reads=0, V_reads=0, F_reads=0,
          TX_reads=0, source_contract=contract['protocol'], parent=DURA_RUN))


def class_ids(classifier, waveform):
    raw = np.array(waveform.contiguous().view(torch.float32).cpu().tolist(), dtype=np.float32).view(np.complex64)
    return classify_aperture(classifier, received_aperture(raw, DEVICE))


@torch.no_grad()
def predict(rt):
    root, source = (Path(rt[key]) for key in ('run_root', 'source_root'))
    frozen = read(root / 'fit.json')
    if (frozen['status'], frozen['steps'], frozen['parent']) != ('SOURCE_FROZEN', STEPS, DURA_RUN):
        raise ValueError('Expected fixed source observation module before any scoring access')
    contract = source_contract(source)
    parent = dura_model(Path(rt['dura_parent']), contract, DEVICE).eval().requires_grad_(False)
    classifier = load_classifier(rt, contract, DEVICE)
    head = ObservationResidual().to(DEVICE).eval()
    head.load_state_dict(torch.load(root / 'observation-residual.pt', map_location=DEVICE, weights_only=True))
    rows, rx, ids = panel(source, contract)
    data = native(source, 'V', contract['counts']['V'])
    jobs = [(int(i), SOURCE[int(r)], data[i]) for i, r in zip(rows, rx, strict=True)]
    reference = Path(rt['dura_parent']) / 'full_native'
    stamp = read(reference / 'source-predictions.json')
    if (stamp['status'] != 'PREDICTIONS_FROZEN' or stamp['physical_ids'] != ids or stamp['views'] != list(VIEWS)
            or stamp['target_reads'] or stamp['source_truth_reads']):
        raise ValueError('Archived controls do not cover the same blind source panel')
    controls = [stamp['modes'].index(name) for name in MODES[:2]]
    predictions, stats = {}, {}
    with np.load(reference / 'predictions.npz', allow_pickle=False) as archive:
        with ThreadPoolExecutor(max_workers=6) as pool:
            for scene in VIEWS:
                replay = pool.map(partial(components, WAVEFORM_NAMESPACE, scene), jobs)
                guesses, diagnostics = [], []
                for start in range(0, len(jobs), BATCH):
                    values, signal = zip(*(next(replay) for _ in range(min(BATCH, len(jobs) - start))), strict=True)
                    raw, exact = map(lambda batch: as_iq(np.stack(batch)), (values, signal))
                    scale, y, received, coarse, action, variance, predicted = observation_context(parent, raw)
                    estimate = head(y, predicted)
                    corrected = y - estimate
                    exact_y = exact / scale
                    def solve(measurement):
                        return complex_iq(parent.unroll(received, coarse, action, variance,
                                                       measurement=measurement)) * scale
                    baseline, restored, oracle = solve(None), solve(corrected), solve(exact_y)
                    guesses.append(np.stack([class_ids(classifier, w) for w in
                                             (raw, baseline, corrected * scale, restored, exact, oracle)]))
                    actual = y - exact_y
                    energy = actual.abs().square().mean(-1)
                    direction_dot = (estimate.conj() * actual).real.mean(-1)
                    diagnostics.append(torch.stack((
                        energy, (corrected - exact_y).abs().square().mean(-1),
                        estimate.abs().square().mean(-1), direction_dot,
                        ((restored - baseline) / scale).abs().square().mean(-1),
                    ), dim=-1).tolist())
                output = np.concatenate(guesses, axis=1)
                if not np.array_equal(output[:2], archive[scene][controls]):
                    raise ValueError(f'Original direct or R17 predictions changed in {scene}')
                predictions[scene] = output
                fields = ('actual_noise_power', 'remaining_noise_power', 'estimate_power',
                          'noise_estimate_dot', 'delivered_edit_power')
                stats[scene] = dict(zip(fields, np.median(np.concatenate(diagnostics), axis=0).tolist(), strict=True))
                print('OBSERVATION_RESIDUAL_PREDICTED', scene, len(jobs), flush=True)
    np.savez(root / 'predictions.npz', **predictions)
    write(root / 'source-predictions.json', dict(status='PREDICTIONS_FROZEN', physical_ids=ids,
          modes=list(MODES), views=list(VIEWS), waveform=stats, source_truth_reads=0, target_reads=0))


def dispatch(runtime, rt, *, worker_module=None, worker_file=__file__,
             phases=('fit', 'predict', 'score')):
    worker_module = __spec__.name if worker_module is None else worker_module
    root = Path(rt['run_root'])
    root.mkdir()
    state = root / 'state.json'
    try:
        min_free_mib = rt.get('gpu_min_free_mib', 12_288)
        cards = available(rt['allowed_gpus'], max_compute_processes=8, min_free_mib=min_free_mib)
        if not cards:
            raise RuntimeError(f'No approved GPU with {min_free_mib} MiB free')
        card = next(gpu for gpu in rt['allowed_gpus'] if gpu in cards)
        for phase in phases:
            visible = '' if phase.startswith('score') else str(card)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=visible, OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1')
            cwd = Path(rt['release_root'])
            entry = ['-m', worker_module]
            if phase.startswith('predict') or (phase == 'fit' and rt.get('fit_in_w24_archive')):
                cwd = Path(rt['w24_release_root'])
                env['PYTHONPATH'] = str(cwd)
                entry = [str(Path(worker_file).resolve())]
            cmd = [sys.executable, '-u', *entry, phase, str(runtime)]
            with (root / f'{phase}.log').open('x') as log:
                worker = subprocess.Popen(cmd, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=log,
                                          stderr=subprocess.STDOUT)
                write(state, dict(status='RUNNING', phase=phase, pid=worker.pid, gpu=visible), exclusive=False)
                if worker.wait():
                    raise RuntimeError(f'{phase} failed, see {phase}.log')
        if 'predict-target' in phases:
            done = dict(status='TARGET_PREDICTIONS_FROZEN', target_truth_reads=0)
        else:
            done = dict(status='SOURCE_SCORED', target_reads=0)
        write(state, done, exclusive=False)
    except Exception as error:
        write(state, dict(status='FAILED', error=str(error)), exclusive=False)
        raise


def main():
    from .publish import release, release_commit

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('publish', 'dispatch', 'fit', 'predict', 'score'))
    parser.add_argument('runtime', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--ssh-config', type=Path)
    args = parser.parse_args()
    rt = read(args.runtime)
    if args.phase == 'publish':
        rt = {key: rt[key] for key in ('project', 'python', 'frozen_sources')}
        project = PurePosixPath(rt['project'])
        runs, releases = project / 'runs', project / 'releases'
        rt.update(run_id=RUN, runner=__spec__.name, code_commit=release_commit(Path.cwd()),
                  run_root=str(runs / RUN), release_root=str(releases / f'{RUN}-release'),
                  source_root=str(releases / f'{DATA_RUN}-release' / 'data' / 'source'),
                  classifier_root=str(runs / AUG_RUN), dura_parent=str(runs / DURA_RUN),
                  w24_release_root=str(releases / f'{W24_RUN}-release'), allowed_gpus=[7, 0, 2, 6])
        rt['external_releases'] = [rt[k] for k in ('source_root', 'classifier_root', 'dura_parent', 'w24_release_root')]
        release(Path.cwd(), args.output, rt, args.ssh_config)
    elif args.phase == 'dispatch':
        dispatch(args.runtime, rt)
    elif args.phase == 'score':
        if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
            raise ValueError('Independent source truth scorer must run without GPUs')
        score_source(args.runtime, modes=MODES, contrasts=CONTRASTS)
    else:
        activate(rt)
        (fit if args.phase == 'fit' else predict)(rt)


if __name__ == '__main__':
    main()
