"""Fit and independently screen one physical cascade on both native source datasets."""

import argparse
from functools import partial
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from experiments.cric_dura_comparison.io import read
from experiments.pamf_lora_main import unified_physical_source_cache as physical
from experiments.pamf_lora_main.unified_physical_cascade_model import RepairBasis, UnifiedPhysicalCascade
from experiments.pamf_lora_main.unified_sync_gain_screen import calibrator_loss
from experiments.pamf_lora_main.unified_teacher_gradient_probe import rms
from experiments.pamf_restoration.models import complex_iq, pair


MODULE = 'experiments.pamf_lora_main.unified_physical_cascade_screen'
RUN = '20261201-phase1-unified-physical-cascade-source-s2026120151-r01'
SEED = 2026120151
CACHE_COMMIT = 'f695b6ca56d405824bab54fd33f6f9edee63369d'
STEPS = (480, 640, 160)
GPUS, BATCH, joint = physical.GPUS, physical.BATCH, physical.joint
experts = physical.experts
READOUTS = ('raw', 'synchronized', 'coarse', 'restored', 'physical_expert')


def partition(ids, *, followup_seed=None, excluded_screens=()):
    selection = experts.selection
    history = selection.used_rows(ids)
    fit, previous = history
    _, formal = experts.formal_train.source_rows(ids, history=history)
    held = (selection.partition(ids, used=previous), experts.partition(ids, history=history))
    used = np.concatenate((fit, previous, formal, *held))
    available = ids[~np.isin(ids, used)]
    screen = np.random.default_rng(SEED + 1).choice(available, 256, replace=False)
    additional = (*excluded_screens, followup_seed) if followup_seed is not None else ()
    for seed in additional:
        available = available[~np.isin(available, screen)]
        screen = np.random.default_rng(seed).choice(available, 256, replace=False)
    return fit, screen


def check_cache(project, dataset):
    proof = read(project / 'runs' / physical.RUN / dataset / 'cache.json')
    expected = dict(status='CACHE_READY', code_commit=CACHE_COMMIT, dataset=dataset, source_role='U_s',
                    expert=physical.EXPERT_RUNS[dataset], fit_cache=physical.fit.RUN, packets=physical.fit.FIT_COUNT,
                    exact_readback=True, source_tx_reads=0, source_v_reads=0, target_reads=0)
    if any(proof.get(key) != value for key, value in expected.items()):
        raise ValueError('Expected the verified same-role expert reference')


@torch.no_grad()
def prepare(model, data, batch):
    listed = [model.prepare(part)[0] for part in data.split(batch)]
    return RepairBasis(*(torch.cat(items) for items in zip(*listed, strict=True)))


def targets(raw, synchronized, expert, clean_logits, raw_logits, sync_logits, expert_logits):
    pseudo = clean_logits.argmax(1)
    raw_ok, sync_ok, expert_ok = (scores.argmax(1) == pseudo for scores in (raw_logits, sync_logits, expert_logits))
    keep_sync = ~expert_ok & sync_ok
    keep_raw = ~expert_ok & ~sync_ok & raw_ok
    chosen = torch.where(keep_sync[:, None], synchronized, torch.where(keep_raw[:, None], raw, expert))
    logits = torch.where(keep_sync[:, None], sync_logits, torch.where(keep_raw[:, None], raw_logits, expert_logits))
    acceptable = expert_ok | sync_ok | raw_ok
    logits = torch.where(acceptable[:, None], logits, clean_logits)
    weight = torch.where(acceptable, torch.where(raw_ok, 1., 1.5), .6)
    counts = dict(expert=int((~keep_sync & ~keep_raw).sum()), sync=int(keep_sync.sum()), raw=int(keep_raw.sum()))
    return chosen, (logits / 2).softmax(1), weight, counts


def waveform_loss(model, practical, clean, desired, weights):
    combined = RepairBasis(*(torch.cat((x,y)) for x, y in zip(practical, clean, strict=True)))
    output, coarse = model.residual(combined)
    act, preserved = output.chunk(2)
    partial, clean_coarse = coarse.chunk(2)
    power = practical.scale.square().squeeze(1).clamp_min(1.e-12)
    fidelity = ((act-desired).abs().square().mean(1) + .35 * (partial-desired).abs().square().mean(1)) / power
    source_spectrum = (torch.fft.fft(act / practical.scale, norm='ortho').abs().square()).log1p()
    target_spectrum = (torch.fft.fft(desired / practical.scale, norm='ortho').abs().square()).log1p()
    spectral = F.smooth_l1_loss(source_spectrum, target_spectrum, reduction='none').mean(1)
    identity = ((preserved-clean.received).abs().square().mean(1)
                + .35 * (clean_coarse-clean.received).abs().square().mean(1)) / clean.scale.square().squeeze(1).clamp_min(1.e-12)
    return ((fidelity + .2 * spectral) * weights).mean() + .7 * identity.mean(), act


@torch.no_grad()
def reference_forward(model, received, dataset):
    if received.ndim != 2 or received.shape[1] != physical.fit.PACKET_SIZE[dataset] or received.dtype != torch.complex64:
        raise ValueError('Expected the registered dataset sample grid')
    paired = dataset == 'wisig'
    presented = pair(received) if paired else received
    final, aligned, coarse, action = model(presented, return_parts=True)
    outputs = (final, aligned, coarse)
    if any(x.shape != presented.shape or x.dtype != presented.dtype for x in outputs):
        raise ValueError('Physical cascade differs from the reference I/Q interface')
    if paired:
        outputs = tuple(complex_iq(x) for x in outputs)
    return (*outputs, action)


@torch.no_grad()
def readouts(model, expert, teacher, views, batch, dataset):
    decisions, statistics = {}, {}
    for name, waveform in views.items():
        predicted, observed = [], []
        shifts, cycles, phase = [], [], []
        for received in waveform.split(batch):
            final, aligned, coarse, action = reference_forward(model, received, dataset)
            score = teacher(torch.cat((received, aligned, coarse, final, expert(received))))
            if not bool(score.isfinite().all()):
                raise FloatingPointError('Nonfinite frozen physical readouts')
            predicted.append(score.argmax(1).reshape(len(READOUTS), len(received)).transpose(0, 1))
            observed.append((rms(final-aligned) / rms(received)).squeeze(1))
            shifts.append(action[0])
            cycles.append(action[1])
            phase.append(action[2])
        decisions[name] = torch.cat(predicted)
        statistics[name] = dict(median_residual_rms=float(torch.cat(observed).median()),
                                median_delay=float(torch.cat(shifts).float().median()),
                                median_absolute_cycles=float(torch.cat(cycles).abs().float().median()),
                                median_absolute_phase_degrees=float(torch.rad2deg(torch.cat(phase).abs()).median()))
    ref = decisions['clean'][:, 0]
    metrics = {}
    for name, items in decisions.items():
        hits = items == ref[:, None]
        metrics[name] = dict(candidates={key: joint.metrics.counts(hits[:, 0], hit)
                                        for key, hit in zip(READOUTS, hits.unbind(1), strict=True)}, **statistics[name])
    return metrics


def passes(views):
    def net(scene):
        q = views[scene]['candidates']['restored']
        return q['recovered'] - q['lost']
    return net('practical_low_urban') >= 6 and net('practical_high') >= 0 and net('clean') >= -2


def worker(runtime, dataset):
    rt = read(runtime)
    if rt['run_id'] != RUN or os.environ.get('CUDA_VISIBLE_DEVICES') != str(GPUS[dataset]):
        raise ValueError('Expected the registered native physical cascade worker')
    start = time.monotonic()
    project = Path(rt['project'])
    check_cache(project, dataset)
    source, ids, spawn = joint.window_screen.source_with_spawn_path(rt, dataset)
    fit, held = partition(np.asarray(ids))
    device = torch.device('cuda')
    clean, raw, clean_logits, raw_logits = physical.fit.load_fit(rt, dataset, fit, device)
    expert, delay, cycles, phase, expert_logits, _ = physical.load_reference(rt, dataset, fit, device)
    batch = BATCH[dataset]
    torch.manual_seed(SEED)
    model = UnifiedPhysicalCascade().to(device)
    teacher = joint.source_teacher(rt, dataset)
    with torch.no_grad():
        _, logits = teacher(torch.cat((clean[:batch], raw[:batch]))).chunk(2)
        torch.testing.assert_close(logits, raw_logits[:batch], rtol=1.e-5, atol=1.e-5)
        initial, _, _, _ = reference_forward(model, raw[:batch], dataset)
        if not torch.equal(initial, raw[:batch]):
            raise ValueError('Expected identity at initialization')
    print('UNIFIED_PHYSICAL_CASCADE_TEACHER_SMOKE', dataset, 'PASS', flush=True)
    calibration_started = time.monotonic()

    def calibrate(i):
        return calibrator_loss(model.sync, clean[i], raw[i], delay[i], cycles[i], phase[i])

    joint.optimizer.train_steps(model.sync, calibrate, device, size=len(raw), batch=batch, steps=STEPS[0],
                                seed=SEED, lr=.001, label='physical-sync', dataset=dataset)
    torch.cuda.synchronize()
    calibrated = time.monotonic()
    model.sync.eval().requires_grad_(False)
    raw_basis, clean_basis = (prepare(model, group, batch) for group in (raw, clean))
    with torch.no_grad():
        sync_scores = torch.cat([teacher(part) for part in raw_basis.aligned.split(batch)])
        normalized = expert / rms(expert) * rms(raw)
        desired, distribution, weight, choices = targets(raw, raw_basis.aligned, normalized, clean_logits,
                                                          raw_logits, sync_scores, expert_logits)
    guided = time.monotonic()

    def restore(i, *, recognize=False):
        practical = RepairBasis(*(field[i] for field in raw_basis))
        intact = RepairBasis(*(field[i] for field in clean_basis))
        loss, output = waveform_loss(model, practical, intact, desired[i], weight[i])
        if recognize:
            output_scores = teacher(output)
            risk = F.kl_div((output_scores/2).log_softmax(1), distribution[i], reduction='batchmean')
            loss = loss + .2 * risk
        return loss

    joint.optimizer.train_steps(model.residual, restore, device, size=len(raw), batch=batch, steps=STEPS[1],
                                seed=SEED+1, lr=.0007, label='physical-waveform', dataset=dataset)
    torch.cuda.synchronize()
    wave_fitted = time.monotonic()
    joint.optimizer.train_steps(model.residual, partial(restore, recognize=True), device, size=len(raw),
                                batch=batch, steps=STEPS[2], seed=SEED+2, lr=.00012,
                                label='physical-recognition', dataset=dataset)
    torch.cuda.synchronize()
    model.eval().requires_grad_(False)
    finished = time.monotonic()
    proof = dict(status='SOURCE_FROZEN', dataset=dataset, code_commit=rt['code_commit'], seed=SEED,
                 architecture=type(model).__name__, parameters=sum(p.numel() for p in model.parameters()),
                 steps=sum(STEPS), stage_steps=list(STEPS), batch=batch, fit_source_u=len(fit),
                 source_reference=physical.RUN, frozen_expert=physical.EXPERT_RUNS[dataset], fitting_targets=choices,
                 source_tx_reads=0, source_v_reads=0, target_reads=0, recognizer_trained=False,
                 preparation_seconds=calibration_started-start, synchronization_seconds=calibrated-calibration_started,
                 stage2_preparation_seconds=guided-calibrated, waveform_seconds=wave_fitted-guided,
                 recognition_seconds=finished-wave_fitted, peak_cuda_bytes=torch.cuda.max_memory_allocated())
    root = Path(rt['run_root']) / dataset
    with (root / 'model.pt').open('xb') as stream:
        torch.save(dict(proof=proof, model=model.state_dict()), stream)
    joint.training.write_atomic(root / 'fit.json', proof)

    test_start = time.monotonic()
    expert_reader = experts.load_expert(rt, dataset, source, ids)
    packets = joint.source_io.packet_arrays(source, held, dataset)
    views = {'clean': joint.source_io.unit_iq(packets),
             **joint.projection.screening_views(packets, held, dataset, spawn)}
    observations = time.monotonic()
    scored = readouts(model, expert_reader, teacher, views, batch, dataset)
    result = dict(status='SOURCE_SCREENED', dataset=dataset, code_commit=rt['code_commit'], packets=len(held),
                  source_role='U_s', source_tx_reads=0, source_v_reads=0, target_reads=0, passes=passes(scored),
                  simulation_seconds=observations-test_start, scoring_seconds=time.monotonic()-observations, views=scored)
    joint.training.write_atomic(root / 'screen.json', result)
    print('UNIFIED_PHYSICAL_CASCADE_SOURCE_SCREENED', dataset, result['passes'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    for name in ('dispatch', 'worker'):
        cmd = commands.add_parser(name)
        cmd.add_argument('runtime', type=Path)
        if name == 'worker':
            cmd.add_argument('dataset', choices=tuple(GPUS))
    pub = commands.add_parser('publish')
    for name in ('repo', 'output', 'context', 'ssh-config'):
        pub.add_argument('--' + name, type=Path, required=True)
    args = vars(parser.parse_args())
    action = args.pop('action')
    dispatch = partial(joint.window_screen.dispatch, run=RUN, module=MODULE, gpus=GPUS)
    publish = partial(joint.window_screen.publish, run=RUN, module=MODULE)
    {'dispatch': dispatch, 'worker': worker, 'publish': publish}[action](**args)
