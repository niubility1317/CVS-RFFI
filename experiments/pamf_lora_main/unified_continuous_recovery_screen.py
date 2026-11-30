"""Fit continuous strengths on paired source IQ and screen one frozen composition."""

import argparse
from functools import partial
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from experiments.cric_dura_comparison.io import read
from experiments.pamf_lora_main import unified_input_restorer_screen as source_io
from experiments.pamf_lora_main import unified_packet_selector_screen as metrics
from experiments.pamf_lora_main import unified_phase_feedback_train as training
from experiments.pamf_lora_main import unified_receive_sync_probe as sync_probe
from experiments.pamf_lora_main import unified_routed_recovery_screen as routed
from experiments.pamf_lora_main import unified_routed_score_probe as checkpoint
from experiments.pamf_lora_main import unified_sync_gain_screen as sync_trial
from experiments.pamf_lora_main import unified_window_identity_screen as identity
from experiments.pamf_lora_main import unified_window_projection_probe as projection
from experiments.pamf_lora_main import unified_window_restorer_screen as window_screen
from experiments.pamf_lora_main.dura_real_gain_fit import as_complex
from experiments.pamf_lora_main.shared_practical_urban_run import source_teacher
from experiments.pamf_lora_main.unified_continuous_recovery_model import RecoveryBasis, UnifiedContinuousRestorer


MODULE = 'experiments.pamf_lora_main.unified_continuous_recovery_screen'
RUN = '20261130-phase1-unified-continuous-sync-spectral-source-s2026113289-r01'
SEED = 2026113289
STEPS = 800
BATCH = {'lora': 8, 'wisig': 32}
GPUS = {'lora': 3, 'wisig': 5}
READOUTS = ('raw', 'spectral_full', 'half', 'full', 'learned')


def fit_and_used(ids):
    fit, policy, prior_screen = routed.partition(ids)
    _, window_panel = window_screen.partition(ids)
    _, identity_panel = identity.partition(ids)
    _, sync_panel = sync_trial.partition(ids)
    used = np.concatenate((window_screen.earlier_panels(ids), fit, policy, prior_screen, window_panel,
                           identity_panel, projection.partition(ids), sync_probe.partition(ids), sync_panel))
    return np.concatenate((fit, policy)), used


def partition(ids):
    fit, used = fit_and_used(ids)
    free = ids[~np.isin(ids, used)]
    screen = np.random.default_rng(SEED + 1).choice(free, projection.COUNT, replace=False)
    return fit, screen


@torch.no_grad()
def cache_basis(model, received, batch):
    rows = [model.basis(part) for part in received.split(batch)]
    return RecoveryBasis(*(torch.cat(column) for column in zip(*rows, strict=True)))


@torch.no_grad()
def cache_profile(model, received, batch):
    local, state = [], []
    for part in received.split(batch):
        basis = model.basis(part)
        local.append(basis.profile)
        state.append(basis.sync_state)
    return torch.cat(local), torch.cat(state)


def strength_objective(model, teacher, basis, clean_profile, clean_state, target_logits, keep_raw):
    local, global_strength = model.strength(basis.profile, basis.sync_state)
    output = model.apply_strength(basis, local, global_strength)
    estimated = teacher(output)
    divergence = F.kl_div(estimated.log_softmax(1), target_logits.softmax(1), reduction='none').sum(1)
    clean_local, clean_global = model.strength(clean_profile, clean_state)
    waveform_change = (output - basis.received).abs().square().mean(-1) / basis.scale.squeeze(1).square().clamp_min(1.e-8)
    return ((divergence * (1. + .5 * keep_raw)).mean()
            + .05 * (waveform_change * keep_raw).mean()
            + .10 * (clean_local.square().mean() + clean_global.square().mean())
            + .005 * (local.mean() + global_strength.mean()))


@torch.no_grad()
def readouts(model, teacher, clean, received, batch):
    labels, outputs, strengths = [], [], []
    for ref, raw in zip(clean.split(batch), received.split(batch), strict=True):
        basis = model.basis(raw)
        local, global_strength = model.strength(basis.profile, basis.sync_state)
        learned = model.apply_strength(basis, local, global_strength)
        spectral = model.apply_strength(basis, torch.ones_like(local), torch.zeros_like(global_strength))
        half = model.apply_strength(basis, torch.full_like(local, .5), torch.full_like(global_strength, .5))
        full = model.apply_strength(basis, torch.ones_like(local), torch.ones_like(global_strength))
        result, predictions = metrics.route_logits(teacher, ref, torch.stack((raw, spectral, half, full, learned), 1))
        if not bool(result.isfinite().all() & predictions.isfinite().all()):
            raise FloatingPointError('Nonfinite continuous recovery scores')
        labels.append(result.argmax(1))
        outputs.append(predictions.argmax(-1))
        strengths.append(torch.cat((local.mean(-1), global_strength), dim=1))
    correct = torch.cat(outputs) == torch.cat(labels)[:, None]
    raw = correct[:, 0]
    amplitude = torch.cat(strengths)
    names = ('spectral', 'timing', 'phase')
    return dict(
        candidates={name: metrics.counts(raw, row) for name, row in zip(READOUTS, correct.unbind(1), strict=True)},
        oracle=metrics.counts(raw, correct.any(1)),
        strength_mean={name: float(column.mean()) for name, column in zip(names, amplitude.unbind(1), strict=True)},
        strength_median={name: float(column.median()) for name, column in zip(names, amplitude.unbind(1), strict=True)},
    )


def passes(views):
    def net(view):
        row = views[view]['candidates']['learned']
        return row['recovered'] - row['lost']
    return net('practical_low_urban') >= 6 and net('practical_high') >= 0 and net('clean') >= -2


def worker(runtime, dataset):
    rt = read(runtime)
    if rt['run_id'] != RUN or os.environ.get('CUDA_VISIBLE_DEVICES') != str(GPUS[dataset]):
        raise ValueError('Expected the registered continuous recovery source worker')
    start = time.monotonic()
    source, ids, spawn_paths = window_screen.source_with_spawn_path(rt, dataset)
    fit, score = partition(np.asarray(ids))
    packets = source_io.packet_arrays(source, fit, dataset)
    observations = window_screen.fit_observations(packets, fit, dataset, spawn_imports=spawn_paths)
    clean, raw = source_io.unit_iq(packets), as_complex(observations)
    batch = BATCH[dataset]
    frozen = checkpoint.load_model(Path(rt['project']), dataset, clean.device)
    torch.manual_seed(SEED)
    model = UnifiedContinuousRestorer().to(clean.device)
    model.sync.load_state_dict(frozen.sync.state_dict(), strict=True)
    model.spectral.load_state_dict(frozen.spectral.state_dict(), strict=True)
    del frozen
    model.sync.eval().requires_grad_(False)
    model.spectral.eval().requires_grad_(False)
    teacher = source_teacher(rt, dataset)
    clean_logits, raw_logits = identity.source_references(teacher, clean, raw, batch)
    keep = clean_logits.argmax(1) == raw_logits.argmax(1)
    target = torch.where(keep[:, None], raw_logits, clean_logits)
    basis = cache_basis(model, raw, batch)
    profile, state = cache_profile(model, clean, batch)
    train_start = time.monotonic()

    def loss(indices):
        sampled = RecoveryBasis(*(value[indices] for value in basis))
        return strength_objective(model, teacher, sampled, profile[indices], state[indices],
                                  target[indices], keep[indices])

    routed.train_steps(model.strength, loss, clean.device, size=len(fit), batch=batch, steps=STEPS,
                       seed=SEED, lr=.001, label='strength', dataset=dataset)
    torch.cuda.synchronize()
    model.eval().requires_grad_(False)
    proof = dict(status='SOURCE_FROZEN', dataset=dataset, code_commit=rt['code_commit'], seed=SEED,
                 architecture=type(model).__name__, parameters=sum(p.numel() for p in model.parameters()),
                 trained_parameters=sum(p.numel() for p in model.strength.parameters()),
                 fit_source_u=len(fit), steps=STEPS, batch=batch,
                 parent_run=routed.RUN, parent_commit=checkpoint.PARENT_COMMIT,
                 source_tx_reads=0, source_v_reads=0, target_reads=0, recognizer_trained=False,
                 preparation_seconds=train_start-start, train_seconds=time.monotonic()-train_start,
                 peak_cuda_bytes=torch.cuda.max_memory_allocated())
    root = Path(rt['run_root']) / dataset
    with (root / 'model.pt').open('xb') as file:
        torch.save(dict(proof=proof, model=model.state_dict()), file)
    training.write_atomic(root / 'fit.json', proof)
    screened = time.monotonic()
    packets = source_io.packet_arrays(source, score, dataset)
    ref = source_io.unit_iq(packets)
    inputs = {'clean': ref, **projection.screening_views(packets, score, dataset, spawn_paths)}
    views = {scene: readouts(model, teacher, ref, received, batch) for scene, received in inputs.items()}
    result = dict(status='SOURCE_SCREENED', dataset=dataset, packets=len(score), code_commit=rt['code_commit'],
                  source_role='U_s', selection='learned continuous strengths', source_tx_reads=0,
                  source_v_reads=0, target_reads=0, passes=passes(views),
                  screening_seconds=time.monotonic()-screened, views=views)
    training.write_atomic(root / 'screen.json', result)
    print('UNIFIED_CONTINUOUS_SOURCE_SCREENED', dataset, result['passes'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    for name in ('dispatch', 'worker'):
        command = actions.add_parser(name)
        command.add_argument('runtime', type=Path)
        if name == 'worker':
            command.add_argument('dataset', choices=tuple(GPUS))
    command = actions.add_parser('publish')
    for name in ('repo', 'output', 'context', 'ssh-config'):
        command.add_argument('--' + name, type=Path, required=True)
    args = vars(parser.parse_args())
    action = args.pop('action')
    handlers = {
        'dispatch': partial(window_screen.dispatch, run=RUN, module=MODULE, gpus=GPUS),
        'worker': worker,
        'publish': partial(window_screen.publish, run=RUN, module=MODULE),
    }
    handlers[action](**args)
