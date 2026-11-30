"""Decompose lawful source-expert corrections in two shared receive coordinates."""

import argparse
from functools import partial
import os
from pathlib import Path
import time

import numpy as np
import torch

from experiments.cric_dura_comparison.io import read
from experiments.pamf_lora_main import unified_best_formal_train as formal_train
from experiments.pamf_lora_main.dura_real_gain_fit import LORA_GAIN, WISIG_PARENT, lora_prior, wisig_models
from experiments.pamf_lora_main.unified_replica_coherence_model import aligned_repetitions
from experiments.pamf_lora_main.unified_teacher_gradient_probe import rms
from experiments.pamf_lora_main.unified_window_restorer import WINDOW, overlap_spectrum, window_spectrum


MODULE = 'experiments.pamf_lora_main.unified_expert_mechanism_probe'
RUN = '20261201-phase1-unified-expert-mechanism-source-s2026120141-r01'
SEED, COUNT, BAND = 2026120141, 192, 8
selection = formal_train.selection
joint = selection.joint
GPUS, BATCH = selection.GPUS, selection.BATCH
READOUTS = ('raw', 'expert', 'rms_matched', 'cap_03', 'cap_30', 'magnitude', 'phase',
            'raw_real_band', 'repeat_real_band')


def partition(ids):
    fit, earlier = selection.used_rows(ids)
    _, extra = formal_train.source_rows(ids)
    used = np.concatenate((fit, extra, earlier, selection.partition(ids)))
    unseen = ids[~np.isin(ids, used)]
    return np.random.default_rng(SEED).choice(unseen, COUNT, replace=False)


def receive_phase(raw):
    """A unit-magnitude coordinate from aligned repetitions of current IQ."""
    normalized = raw / rms(raw)
    aligned, valid, quality, _ = aligned_repetitions(normalized)
    coverage = valid.sum(dim=1)
    consensus = (normalized + aligned.sum(dim=1)) / (1 + coverage)
    unit = consensus / consensus.abs().clamp_min(1.e-6)
    reliable = (quality >= .15) & (coverage >= 2) & (consensus.abs() >= .1)
    return torch.where(reliable, unit, 1.), reliable.float().mean(dim=1)


def positive_band_edit(observed, reference):
    y, x = (z.unflatten(-1, (-1, BAND)) for z in (observed, reference))
    power = y.abs().square().sum(dim=-1)
    projection = (x * y.conj()).real.sum(dim=-1) / power.clamp_min(1.e-8)
    gain = torch.where(power > 1.e-8, projection.clamp(0, 2.), 1.)
    return observed * (gain.repeat_interleave(BAND, dim=-1) - 1)


def candidates(raw, expert, window):
    if expert.shape != raw.shape or not expert.is_complex() or not raw.is_complex():
        raise ValueError('Expected matching native IQ for both physical paths')
    scale = rms(raw)
    aligned_scale = expert / rms(expert) * scale
    full_edit = aligned_scale - raw
    relative_rms = rms(full_edit) / scale
    capped = [raw + full_edit * (limit / relative_rms).clamp(max=1) for limit in (.03, .30)]

    y, x = (window_spectrum(z / scale, window) for z in (raw, aligned_scale))
    raw_phase = torch.where(y.abs() >= 1.e-6, y / y.abs().clamp_min(1.e-6), 0.)
    expert_phase = torch.where(x.abs() >= 1.e-6, x / x.abs().clamp_min(1.e-6), raw_phase)
    mag = raw + scale * overlap_spectrum(raw_phase * x.abs() - y, window)
    phase = raw + scale * overlap_spectrum(expert_phase * y.abs() - y, window)
    ordinary = raw + scale * overlap_spectrum(positive_band_edit(y, x), window)

    orientation, coverage = receive_phase(raw)
    ry, rx = (window_spectrum(z * orientation.conj() / scale, window) for z in (raw, aligned_scale))
    rotated = raw + scale * orientation * overlap_spectrum(positive_band_edit(ry, rx), window)
    outputs = (raw, expert, aligned_scale, *capped, mag, phase, ordinary, rotated)
    return outputs, coverage, relative_rms.squeeze(1)


@torch.no_grad()
def score(expert, teacher, views, batch):
    decisions, shape = {}, {}
    for name, data in views.items():
        predictions, coverage, full_rms, errors = [], [], [], []
        window = torch.hann_window(WINDOW, device=data.device, dtype=data.real.dtype).sqrt()
        for raw in data.split(batch):
            signals, support, relative = candidates(raw, expert(raw), window)
            logits = teacher(torch.cat(signals))
            if not bool(logits.isfinite().all()):
                raise FloatingPointError('Nonfinite source expert score')
            predictions.append(logits.argmax(1).reshape(len(READOUTS), len(raw)).transpose(0, 1))
            coverage.append(support)
            full_rms.append(relative)
            target = signals[2]
            norm = (target-raw).abs().square().mean(1).clamp_min(1.e-8)
            residual = torch.stack([(u-target).abs().square().mean(1)/norm for u in signals[5:]], dim=1)
            errors.append(residual)
        decisions[name] = torch.cat(predictions)
        shape[name] = dict(median_expert_change_rms=float(torch.cat(full_rms).median()),
                           median_gauge_coverage=float(torch.cat(coverage).median()),
                           median_edit_errors=dict(zip(READOUTS[5:], torch.cat(errors).median(dim=0).values.tolist(), strict=True)))
    matched = decisions['clean'][:, 0]
    result = {}
    for name, class_ids in decisions.items():
        hits = class_ids == matched[:, None]
        result[name] = dict(candidates={key: joint.metrics.counts(hits[:, 0], values)
                                       for key, values in zip(READOUTS, hits.unbind(1), strict=True)},
                            **shape[name])
    return result


@torch.no_grad()
def load_expert(runtime, dataset, source, ids):
    project = Path(runtime['project'])
    if dataset == 'lora':
        expert_source, contract, expert = lora_prior(project)
        if len(expert_source) != len(source) or contract['counts']['U_s'] != len(ids):
            raise ValueError('LoRa source role mismatch')
        return expert
    _, expert_ids, tagged = wisig_models(project, runtime['frozen_sources'])
    if not np.array_equal(np.asarray(expert_ids), np.asarray(ids)):
        raise ValueError('WiSig source role mismatch')
    return lambda y: tagged(y)[0]


@torch.no_grad()
def worker(runtime, dataset):
    rt = read(runtime)
    if rt['run_id'] != RUN or os.environ.get('CUDA_VISIBLE_DEVICES') != str(GPUS[dataset]):
        raise ValueError('Expected the registered expert-probe worker')
    started = time.monotonic()
    source, ids, spawn = joint.window_screen.source_with_spawn_path(rt, dataset)
    expert = load_expert(rt, dataset, source, ids)
    teacher = joint.source_teacher(rt, dataset)
    ids = partition(np.asarray(ids))
    packets = joint.source_io.packet_arrays(source, ids, dataset)
    clean = joint.source_io.unit_iq(packets)
    if expert(clean[:2]).shape != clean[:2].shape or not bool(teacher(clean[:2]).isfinite().all()):
        raise ValueError('Invalid real-source no-query expert smoke')
    print('UNIFIED_EXPERT_MECHANISM_REAL_SOURCE_SMOKE', dataset, 'PASS', flush=True)
    inputs = {'clean': clean, **joint.projection.screening_views(packets, ids, dataset, spawn)}
    prepared = time.monotonic()
    views = score(expert, teacher, inputs, BATCH[dataset])
    result = dict(status='SOURCE_DIAGNOSTIC', dataset=dataset, code_commit=rt['code_commit'], seed=SEED,
                  source_role='U_s', expert=LORA_GAIN if dataset=='lora' else WISIG_PARENT,
                  packets=COUNT, source_tx_reads=0, source_v_reads=0, target_reads=0, optimizer_steps=0,
                  preparation_seconds=prepared-started, scoring_seconds=time.monotonic()-prepared, views=views)
    joint.training.write_atomic(Path(rt['run_root']) / dataset / 'diagnostic.json', result)
    print('UNIFIED_EXPERT_MECHANISM_COMPLETE', dataset, flush=True)


def dispatch(runtime):
    root = joint.window_screen.run_workers(runtime, run=RUN, module=MODULE, gpus=GPUS)
    if any(read(root / side / 'diagnostic.json')['status'] != 'SOURCE_DIAGNOSTIC' for side in GPUS):
        raise ValueError('Incomplete matched expert evidence')
    joint.training.write_atomic(root / 'state.json', dict(status='COMPLETE', diagnostic_ready=True))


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
    publish = partial(joint.window_screen.publish, run=RUN, module=MODULE)
    {'dispatch': dispatch, 'worker': worker, 'publish': publish}[action](**args)
