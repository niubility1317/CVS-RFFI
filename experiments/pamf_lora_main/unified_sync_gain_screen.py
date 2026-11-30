"""Train and screen one IQ-only synchronization and gain architecture."""

import argparse
from functools import partial
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from experiments.cric_dura_comparison.io import read, tensor
from experiments.pamf_lora_main import unified_input_restorer_screen as source_io
from experiments.pamf_lora_main import unified_phase_feedback_source_probe as metrics
from experiments.pamf_lora_main import unified_phase_feedback_train as training
from experiments.pamf_lora_main import unified_receive_sync_probe as sync_probe
from experiments.pamf_lora_main import unified_window_alignment_probe as alignment
from experiments.pamf_lora_main import unified_window_identity_screen as identity
from experiments.pamf_lora_main import unified_window_projection_probe as projection
from experiments.pamf_lora_main import unified_window_restorer_screen as window_screen
from experiments.pamf_lora_main.dura_real_gain_fit import as_complex
from experiments.pamf_lora_main.shared_practical_pairs_run import teacher_kl
from experiments.pamf_lora_main.shared_practical_urban_run import source_teacher
from experiments.pamf_lora_main.unified_sync_gain_model import (
    MAX_CYCLES, MAX_SHIFT, PHASE_CONFIDENCE, TIMING_CONFIDENCE, UnifiedSyncGainRestorer, advance, undo_ramp,
)


MODULE = 'experiments.pamf_lora_main.unified_sync_gain_screen'
RUN = '20261130-phase1-unified-sync-gain-source-s2026113251-r01'
SEED, SCREEN_SEED = 2026113251, 2026113252
STEPS_SYNC, STEPS_GAIN = 500, 500
SYNC_BATCH = {'lora': 8, 'wisig': 64}
GPUS = {'lora': 3, 'wisig': 5}
BRANCHES = ('fused', 'gain_only', 'sync_only')


def partition(ids):
    fit, last = window_screen.partition(ids)
    _, identity_screen = identity.partition(ids)
    used = np.concatenate((window_screen.earlier_panels(ids), fit, last, identity_screen,
                           projection.partition(ids), sync_probe.partition(ids)))
    free = ids[~np.isin(ids, used)]
    chosen = np.random.default_rng(SCREEN_SEED).choice(free, projection.COUNT, replace=False)
    return fit, chosen


def paired_phase(clean, received, delay, cycles):
    reference = advance(clean, -delay)
    unramped = undo_ramp(received, cycles, received.real.new_zeros(len(received)))
    cross = (unramped * reference.conj()).sum(-1)
    power = unramped.abs().square().sum(-1) * reference.abs().square().sum(-1)
    return torch.view_as_real(cross / power.clamp_min(1.e-8).sqrt())


def paired_calibration(clean, received):
    _, delay, cycles = alignment.aligned_replays(clean, received, max_shift=MAX_SHIFT)
    return delay, cycles, paired_phase(clean, received, delay, cycles)


@torch.no_grad()
def calibration_targets(clean, received, batch):
    rows = [paired_calibration(ref, raw) for ref, raw in zip(clean.split(batch), received.split(batch), strict=True)]
    return tuple(torch.cat(column) for column in zip(*rows, strict=True))


def calibrator_loss(estimator, clean, received, delay, cycles, phase_vector):
    timing, ramp, phase = estimator(torch.cat((received, clean)))
    zeros = torch.zeros_like(delay)
    phase_identity = torch.stack((torch.ones_like(phase_vector[:, 0]), torch.zeros_like(phase_vector[:, 0])), -1)
    return (F.cross_entropy(timing, torch.cat((delay, zeros)) + MAX_SHIFT)
            + .65 * F.cross_entropy(ramp, torch.cat((cycles, zeros)) + MAX_CYCLES)
            + 1.5 * F.mse_loss(phase, torch.cat((phase_vector, phase_identity))))


def gain_loss(model, teacher, clean, received, synced_clean, synced_received, clean_logits, fit_logits):
    fused, kept = model.apply_gain(torch.cat((received, clean)), torch.cat((synced_received, synced_clean))).chunk(2)
    guessed, preserved = teacher(torch.cat((fused, kept))).chunk(2)
    received_power = synced_received.abs().square().mean(-1).clamp_min(1.e-8)
    clean_power = clean.abs().square().mean(-1).clamp_min(1.e-8)
    return (teacher_kl(fit_logits, guessed) + .5 * teacher_kl(clean_logits, preserved)
            + .1 * training.squared_error(fused, synced_received, received_power)
            + 1.5 * training.squared_error(kept, clean, clean_power))


def fit_stage(part, dataset, steps, batch, samples, seed, lr, compute_loss, heads):
    optimizer = torch.optim.AdamW(part.parameters(), lr=lr, weight_decay=1.e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=.1 * lr)
    rng = np.random.default_rng(seed)
    for step in range(1, steps + 1):
        indices = tensor(rng.choice(window_screen.FIT_COUNT, batch, replace=False), samples.device)
        optimizer.zero_grad(set_to_none=True)
        loss = compute_loss(indices)
        if not bool(loss.isfinite()):
            raise FloatingPointError('Nonfinite source recovery loss')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(part.parameters(), 1., error_if_nonfinite=True)
        if step == 1:
            for head in heads:
                if head.weight.grad is None:
                    raise ValueError('Expected a connected real-source gradient on each active head')
            print('UNIFIED_SYNC_GAIN_REAL_SOURCE_SMOKE', dataset, seed, 'PASS', flush=True)
        optimizer.step()
        schedule.step()
        if step == 1 or step % 100 == 0:
            print('UNIFIED_SYNC_GAIN_SOURCE_STEP', dataset, seed, step, float(loss.detach()), flush=True)


@torch.no_grad()
def sync_metrics(model, ref, received, batch):
    true_shift, true_cycles, vector = calibration_targets(ref, received, batch)
    pred = [model.sync.decode(*model.sync(raw)) for raw in received.split(batch)]
    shift, cycles, phase = (torch.cat(column) for column in zip(*pred, strict=True))
    angle = torch.atan2(vector[:, 1], vector[:, 0])
    difference = torch.polar(torch.ones_like(angle), phase - angle).angle()
    return dict(shift_exact=int((shift == true_shift).sum()), ramp_exact=int((cycles == true_cycles).sum()),
                shift_applied=int(shift.count_nonzero()), ramp_applied=int(cycles.count_nonzero()),
                phase_applied=int((phase.abs() >= .01).sum()),
                median_phase_error_deg=float(difference.abs().rad2deg().median()))


def promotion(views):
    def net(scene):
        readout = views[scene]['common/fused']['all']
        return readout['recovered'] - readout['lost']
    return net('practical_low_urban') >= 6 and net('practical_high') >= 0 and net('clean') >= -2


def worker(runtime, dataset):
    rt = read(runtime)
    if rt['run_id'] != RUN or os.environ.get('CUDA_VISIBLE_DEVICES') != str(GPUS[dataset]):
        raise ValueError('Expected the source-only synchronization and gain worker')
    started = time.monotonic()
    source, ids, spawn_paths = window_screen.source_with_spawn_path(rt, dataset)
    fit, score = partition(np.asarray(ids))
    packets = source_io.packet_arrays(source, fit, dataset)
    simulated = window_screen.fit_observations(packets, fit, dataset, spawn_imports=spawn_paths)
    clean, observed = source_io.unit_iq(packets), as_complex(simulated)
    sync_batch, gain_batch = SYNC_BATCH[dataset], window_screen.BATCH[dataset]
    delay, cycles, phase = calibration_targets(clean, observed, sync_batch)
    torch.manual_seed(SEED)
    model = UnifiedSyncGainRestorer().to(clean.device)
    sync_started = time.monotonic()

    def calibration(indices):
        return calibrator_loss(model.sync, clean[indices], observed[indices], delay[indices], cycles[indices], phase[indices])

    fit_stage(model.sync, dataset, STEPS_SYNC, sync_batch, clean, SEED, .001, calibration,
              (model.sync.timing, model.sync.ramp, model.sync.phase))
    torch.cuda.synchronize()
    synced = time.monotonic()
    model.sync.eval().requires_grad_(False)
    teacher = source_teacher(rt, dataset)
    clean_logits, raw_logits = identity.source_references(teacher, clean, observed, gain_batch)
    match_raw = (clean_logits.argmax(1) == raw_logits.argmax(1))[:, None]
    fit_logits = torch.where(match_raw, raw_logits, clean_logits)
    with torch.no_grad():
        synced_clean = torch.cat([model.sync.correct(signal) for signal in clean.split(sync_batch)])
        synced_observed = torch.cat([model.sync.correct(signal) for signal in observed.split(sync_batch)])
    gain_started = time.monotonic()

    def fit_gain(indices):
        return gain_loss(model, teacher, clean[indices], observed[indices], synced_clean[indices],
                         synced_observed[indices], clean_logits[indices], fit_logits[indices])

    fit_stage(model.gain, dataset, STEPS_GAIN, gain_batch, clean, SEED + 1, .0003, fit_gain, (model.gain[-1],))
    torch.cuda.synchronize()
    model.eval().requires_grad_(False)
    proof = dict(status='SOURCE_FROZEN', dataset=dataset, code_commit=rt['code_commit'],
                 architecture=type(model).__name__, parameters=sum(p.numel() for p in model.parameters()),
                 seed=SEED, fit_source_u=len(fit), steps_sync=STEPS_SYNC, steps_gain=STEPS_GAIN,
                 batch_sync=sync_batch, batch_gain=gain_batch, shifts=MAX_SHIFT, cycles=MAX_CYCLES,
                 timing_confidence=TIMING_CONFIDENCE, phase_confidence=PHASE_CONFIDENCE,
                 source_tx_reads=0, source_v_reads=0, target_reads=0, recognizer_trained=False,
                 setup_seconds=sync_started-started, sync_seconds=synced-sync_started,
                 gain_setup_seconds=gain_started-synced, gain_seconds=time.monotonic()-gain_started,
                 peak_cuda_bytes=torch.cuda.max_memory_allocated())
    root = Path(rt['run_root']) / dataset
    with (root / 'model.pt').open('xb') as file:
        torch.save(dict(proof=proof, model=model.state_dict()), file)
    training.write_atomic(root / 'fit.json', proof)
    score_started = time.monotonic()
    fresh = source_io.packet_arrays(source, score, dataset)
    ref = source_io.unit_iq(fresh)
    practical = projection.screening_views(fresh, score, dataset, spawn_paths)
    views, estimates = {}, {}
    with torch.no_grad():
        for name, received in {'clean': ref, **practical}.items():
            views[name] = metrics.measure({'common': model}, teacher, ref, received, gain_batch, branches=BRANCHES)
            estimates[name] = sync_metrics(model, ref, received, sync_batch)
    result = dict(status='SOURCE_SCREENED', dataset=dataset, code_commit=rt['code_commit'],
                  packets=len(score), source_role='U_s', source_tx_reads=0, source_v_reads=0, target_reads=0,
                  passes=promotion(views), screening_seconds=time.monotonic()-score_started,
                  physical_estimates=estimates, views=views)
    training.write_atomic(root / 'screen.json', result)
    print('UNIFIED_SYNC_GAIN_SOURCE_SCREENED', dataset, result['passes'], flush=True)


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
