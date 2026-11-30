"""Fit a shared native/full clock decision using paired source endpoint risk."""

import argparse
from functools import partial
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from experiments.cric_dura_comparison.io import read
from experiments.pamf_lora_main import unified_continuous_recovery_screen as previous
from experiments.pamf_lora_main import unified_continuous_timing_probe as checkpoint
from experiments.pamf_lora_main import unified_input_restorer_screen as source_io
from experiments.pamf_lora_main import unified_packet_selector_screen as metrics
from experiments.pamf_lora_main import unified_phase_feedback_train as training
from experiments.pamf_lora_main import unified_routed_recovery_screen as optimizer
from experiments.pamf_lora_main import unified_window_identity_screen as identity
from experiments.pamf_lora_main import unified_window_projection_probe as projection
from experiments.pamf_lora_main import unified_window_restorer_screen as window_screen
from experiments.pamf_lora_main.dura_real_gain_fit import as_complex
from experiments.pamf_lora_main.shared_practical_urban_run import source_teacher
from experiments.pamf_lora_main.unified_continuous_recovery_model import RecoveryBasis
from experiments.pamf_lora_main.unified_joint_clock_model import JOINT_THRESHOLD, UnifiedJointClockRestorer


MODULE = 'experiments.pamf_lora_main.unified_joint_clock_screen'
RUN = '20261130-phase1-unified-joint-clock-source-s2026113307-r01'
SEED = 2026113307
STEPS = 600
BATCH = {'lora': 4, 'wisig': 32}
GPUS = previous.GPUS
READOUTS = ('raw', 'previous', 'native', 'synchronized', 'selected')


def partition(ids):
    fit, used = previous.fit_and_used(ids)
    _, previous_screen = previous.partition(ids)
    free = ids[~np.isin(ids, np.concatenate((used, previous_screen)))]
    screen = np.random.default_rng(SEED + 1).choice(free, projection.COUNT, replace=False)
    return fit, screen


def objective(model, teacher, basis, clean_profile, clean_state, target, keep_raw):
    strengths = model.strength(basis.profile, basis.sync_state)
    native, synchronized, probability = model.endpoints(basis, *strengths)
    logits = teacher(torch.cat((native, synchronized))).chunk(2)
    expected = target.softmax(1)
    losses = [F.kl_div(part.log_softmax(1), expected, reduction='none').sum(1) for part in logits]
    risk = (1 - probability) * losses[0] + probability * losses[1]
    clean_local, clean_global = model.strength(clean_profile, clean_state)
    native_change = (native - basis.received).abs().square().mean(-1) / basis.scale.squeeze(1).square().clamp_min(1.e-8)
    return ((risk * (1. + .5 * keep_raw)).mean()
            + .05 * (native_change * keep_raw).mean()
            + .10 * (clean_local.square().mean() + clean_global.square().mean())
            + .005 * (strengths[0].mean() + strengths[1].mean()))


@torch.no_grad()
def readout_decisions(model, previous_model, teacher, received, batch):
    predictions, scores = [], []
    for raw in received.split(batch):
        basis = model.basis(raw)
        old = previous_model.apply_strength(basis, *previous_model.strength(basis.profile, basis.sync_state))
        native, synchronized, probability = model.endpoints(basis, *model.strength(basis.profile, basis.sync_state))
        logits = teacher(torch.cat((raw, old, native, synchronized)))
        if not bool(logits.isfinite().all() & probability.isfinite().all()):
            raise FloatingPointError('Nonfinite joint timing readout')
        direct, previous, native_label, sync_label = logits.argmax(1).split(len(raw))
        selected = torch.where(probability > JOINT_THRESHOLD, sync_label, native_label)
        predictions.append(torch.stack((direct, previous, native_label, sync_label, selected), dim=1))
        scores.append(probability)
    return torch.cat(predictions), torch.cat(scores)


def summarize_readouts(reference, predictions, probability):
    correct = predictions == reference[:, None]
    raw = correct[:, 0]
    return dict(candidates={name: metrics.counts(raw, values)
                            for name, values in zip(READOUTS, correct.unbind(1), strict=True)},
                endpoint_oracle=metrics.counts(raw, correct[:, 2:4].any(1) | raw),
                selected_joint=int((probability > JOINT_THRESHOLD).sum()),
                joint_mean=float(probability.mean()), joint_max=float(probability.max()))


def screen_readouts(model, previous_model, teacher, inputs, batch):
    decisions = {name: readout_decisions(model, previous_model, teacher, values, batch)
                 for name, values in inputs.items()}
    # Rows align by source packet across every scene. Clean direct is the shared reference.
    reference = decisions['clean'][0][:, 0]
    return {name: summarize_readouts(reference, predictions, probability)
            for name, (predictions, probability) in decisions.items()}


def passes(views):
    def net(name):
        row = views[name]['candidates']['selected']
        return row['recovered'] - row['lost']
    return net('practical_low_urban') >= 6 and net('practical_high') >= 0 and net('clean') >= -2


def worker(runtime, dataset):
    rt = read(runtime)
    if rt['run_id'] != RUN or os.environ.get('CUDA_VISIBLE_DEVICES') != str(GPUS[dataset]):
        raise ValueError('Expected the registered joint timing worker')
    started = time.monotonic()
    source, ids, spawn_paths = window_screen.source_with_spawn_path(rt, dataset)
    fit, score = partition(np.asarray(ids))
    packets = source_io.packet_arrays(source, fit, dataset)
    practical = window_screen.fit_observations(packets, fit, dataset, spawn_imports=spawn_paths)
    clean, raw = source_io.unit_iq(packets), as_complex(practical)
    batch, profile_batch = BATCH[dataset], previous.BATCH[dataset]
    previous_model = checkpoint.load_model(Path(rt['project']), dataset, clean.device)
    torch.manual_seed(SEED)
    model = UnifiedJointClockRestorer().to(clean.device)
    model.initialize_from(previous_model)
    model.sync.eval().requires_grad_(False)
    model.spectral.eval().requires_grad_(False)
    teacher = source_teacher(rt, dataset)
    clean_logits, raw_logits = identity.source_references(teacher, clean, raw, profile_batch)
    keep = clean_logits.argmax(1) == raw_logits.argmax(1)
    target = torch.where(keep[:, None], raw_logits, clean_logits)
    basis = previous.cache_basis(model, raw, profile_batch)
    profile, state = previous.cache_profile(model, clean, profile_batch)
    train_start = time.monotonic()

    def fit_loss(indices):
        subset = RecoveryBasis(*(value[indices] for value in basis))
        return objective(model, teacher, subset, profile[indices], state[indices], target[indices], keep[indices])

    optimizer.train_steps(model.strength, fit_loss, clean.device, size=len(fit), batch=batch,
                          steps=STEPS, seed=SEED, lr=.0005, label='joint-clock', dataset=dataset)
    torch.cuda.synchronize()
    model.eval().requires_grad_(False)
    proof = dict(status='SOURCE_FROZEN', dataset=dataset, code_commit=rt['code_commit'], seed=SEED,
                 architecture=type(model).__name__, parameters=sum(p.numel() for p in model.parameters()),
                 trained_parameters=sum(p.numel() for p in model.strength.parameters()),
                 fit_source_u=len(fit), steps=STEPS, batch=batch, joint_threshold=JOINT_THRESHOLD,
                 parent_run=previous.RUN, frozen_parent_commit=checkpoint.PARENT_COMMIT,
                 source_tx_reads=0, source_v_reads=0, target_reads=0, recognizer_trained=False,
                 preparation_seconds=train_start-started, training_seconds=time.monotonic()-train_start,
                 peak_cuda_bytes=torch.cuda.max_memory_allocated())
    root = Path(rt['run_root']) / dataset
    with (root / 'model.pt').open('xb') as file:
        torch.save(dict(proof=proof, model=model.state_dict()), file)
    training.write_atomic(root / 'fit.json', proof)
    screen_start = time.monotonic()
    packets = source_io.packet_arrays(source, score, dataset)
    ref = source_io.unit_iq(packets)
    inputs = {'clean': ref, **projection.screening_views(packets, score, dataset, spawn_paths)}
    views = screen_readouts(model, previous_model, teacher, inputs, profile_batch)
    result = dict(status='SOURCE_SCREENED', dataset=dataset, packets=len(score), code_commit=rt['code_commit'],
                  source_role='U_s', selection='complete joint timing or native clock', source_tx_reads=0,
                  source_v_reads=0, target_reads=0, passes=passes(views),
                  screening_seconds=time.monotonic()-screen_start, views=views)
    training.write_atomic(root / 'screen.json', result)
    print('UNIFIED_JOINT_CLOCK_SOURCE_SCREENED', dataset, result['passes'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    for name in ('dispatch', 'worker'):
        command = commands.add_parser(name)
        command.add_argument('runtime', type=Path)
        if name == 'worker':
            command.add_argument('dataset', choices=tuple(GPUS))
    command = commands.add_parser('publish')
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
