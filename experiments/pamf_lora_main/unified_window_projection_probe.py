"""Measure bounded short-time repair capacity from lawful source IQ pairs."""

import argparse
from functools import partial
import os
from pathlib import Path
import time

import numpy as np
import torch

from experiments.cric_dura_comparison.io import read
from experiments.pamf_lora_main import unified_input_restorer_screen as prior
from experiments.pamf_lora_main import unified_phase_feedback_source_probe as probe
from experiments.pamf_lora_main import unified_phase_feedback_train as training
from experiments.pamf_lora_main import unified_window_restorer_screen as window_screen
from experiments.pamf_lora_main.dura_real_gain_fit import as_complex
from experiments.pamf_lora_main.shared_practical_urban_run import source_teacher
from experiments.pamf_lora_main.unified_window_restorer import (
    GAIN_BOUND, PHASE_BOUND, WINDOW, overlap_spectrum, window_spectrum,
)


MODULE = 'experiments.pamf_lora_main.unified_window_projection_probe'
RUN = '20261130-phase1-unified-window-projection-source-s2026113203-r02'
SAMPLE_SEED, COUNT = 2026113203, 256
GPUS = {'lora': 3, 'wisig': 5}
BAND = 8
BRANCHES = ('energy_gain', 'band_phase', 'band_joint', 'bin_joint')


def partition(ids):
    recent_fit, recent_test = window_screen.partition(ids)
    used = np.concatenate((window_screen.earlier_panels(ids), recent_fit, recent_test))
    unused = ids[~np.isin(ids, used)]
    return np.random.default_rng(SAMPLE_SEED).choice(unused, COUNT, replace=False)


def bounded_response(reference, observed, group):
    """Fit one bounded complex multiplier per group using paired spectral IQ."""
    grouping = (-1, group)
    expected = reference.unflatten(-1, grouping)
    measured = observed.unflatten(-1, grouping)
    power = measured.abs().square().sum(-1)
    active = power > 1.e-10
    safe_power = torch.where(active, power, 1.)
    cross = (expected * measured.conj()).sum(-1)
    phase = torch.where(active, cross.angle().clamp(-2 * PHASE_BOUND, 2 * PHASE_BOUND), 0.)
    rotation = torch.polar(torch.ones_like(phase), phase)
    magnitude = ((expected.abs().square().sum(-1) / safe_power).sqrt()).clamp(1 - GAIN_BOUND, 1 + GAIN_BOUND)
    radial = ((cross * rotation.conj()).real / safe_power).clamp(1 - GAIN_BOUND, 1 + GAIN_BOUND)
    energy_gain = torch.where(active, magnitude, 1.)
    joint_gain = torch.where(active, radial, 1.)
    return energy_gain, rotation, joint_gain * rotation


def project_pair(reference, observed, window):
    if (reference.shape != observed.shape or observed.ndim != 2 or not observed.shape[0]
            or observed.shape[1] not in (256, 8192)
            or not (reference.is_complex() and observed.is_complex())):
        raise ValueError('Expected aligned nonempty pairs of native complex packets')
    scale = observed.abs().square().mean(-1, keepdim=True).clamp_min(1.e-12).sqrt()
    values = window_spectrum(observed / scale, window)
    expected = window_spectrum(reference / scale, window)
    gain, phase, joint = bounded_response(expected, values, BAND)
    _, _, fine_joint = bounded_response(expected, values, 1)
    masks = [mask.repeat_interleave(BAND, dim=-1) for mask in (gain, phase, joint)]
    masks.append(fine_joint)
    return tuple(observed + scale * overlap_spectrum(values * (mask - 1), window) for mask in masks)


@torch.no_grad()
def decision_reference(teacher, clean, batch):
    logits = torch.cat([teacher(values) for values in clean.split(batch)])
    if not bool(logits.isfinite().all()):
        raise FloatingPointError('Nonfinite paired clean logits')
    confidence, labels = logits.softmax(1).max(1)
    return (np.asarray(labels.tolist(), dtype=np.int64),
            np.asarray((confidence >= probe.CONFIDENCE).tolist(), dtype=bool))


@torch.no_grad()
def measure(teacher, clean, values, labels, sure, batch):
    names = ('raw', *BRANCHES)
    decisions, errors = [], []
    window = torch.hann_window(WINDOW, device=values.device, dtype=values.real.dtype).sqrt()
    for ref, obs in zip(clean.split(batch), values.split(batch), strict=True):
        waveforms = (obs, *project_pair(ref, obs, window))
        logits = teacher(torch.cat(waveforms)).unflatten(0, (len(names), len(obs)))
        power = ref.abs().square().mean(-1).clamp_min(1.e-8)
        normalized = torch.stack([(wave - ref).abs().square().mean(-1) / power for wave in waveforms])
        if not bool(logits.isfinite().all()) or not bool(normalized.isfinite().all()):
            raise FloatingPointError('Nonfinite projected source waveform or classifier output')
        decisions.append(np.asarray(logits.argmax(2).tolist(), dtype=np.int64))
        errors.append(np.asarray(normalized.tolist(), dtype=np.float32))
    decisions = np.concatenate(decisions, axis=1)
    errors = np.concatenate(errors, axis=1)
    include = np.ones(len(labels), dtype=bool)
    rows = {
        name: dict(all=probe.matched_counts(labels, decisions[0], predicted, include),
                   high_confidence=probe.matched_counts(labels, decisions[0], predicted, sure),
                   median_nmse=float(np.median(error)))
        for name, predicted, error in zip(names, decisions, errors, strict=True)
    }
    correct = decisions == labels
    rows['union_rescues'] = int((~correct[0] & correct[1:].any(0)).sum())
    return rows


def screening_views(packets, ids, dataset, spawn_imports):
    parts = (slice(None, len(ids) // 2), slice(len(ids) // 2, None))
    batches = [(packets[part], ids[part], scene) for scene in probe.PRACTICAL for part in parts]
    arrays = window_screen.simulate_batches(batches, dataset, spawn_imports)
    return {scene: as_complex(np.concatenate(arrays[2 * index:2 * index + 2]))
            for index, scene in enumerate(probe.PRACTICAL)}


def joint_capacity(views):
    def net(scene):
        row = views[scene]['band_joint']['all']
        return row['recovered'] - row['lost']
    return net('practical_low_urban') >= 6 and net('practical_high') >= 0 and net('clean') >= -2


@torch.no_grad()
def worker(runtime, dataset):
    rt = read(runtime)
    if rt['run_id'] != RUN or os.environ.get('CUDA_VISIBLE_DEVICES') != str(GPUS[dataset]):
        raise ValueError('Expected the preregistered paired-source projection worker')
    start = time.monotonic()
    source, ids, spawn_imports = window_screen.source_with_spawn_path(rt, dataset)
    ids = partition(np.asarray(ids))
    packets = prior.packet_arrays(source, ids, dataset)
    practical = screening_views(packets, ids, dataset, spawn_imports)
    teacher = source_teacher(rt, dataset)
    clean = prior.unit_iq(packets)
    batch = window_screen.BATCH[dataset]
    labels, sure = decision_reference(teacher, clean, batch)
    if len(labels) != COUNT:
        raise ValueError('Projection panel is incomplete')
    high = practical['practical_high']
    measure(teacher, clean[:batch], high[:batch], labels[:batch], sure[:batch], batch)
    print('UNIFIED_PROJECTION_REAL_SOURCE_SMOKE', dataset, 'PASS', flush=True)
    prepared = time.monotonic()
    views = {scene: measure(teacher, clean, values, labels, sure, batch)
             for scene, values in {'clean': clean, **practical}.items()}
    proof = dict(status='SOURCE_SCREENED', dataset=dataset, packets=COUNT, source_role='U_s',
                 code_commit=rt['code_commit'], sample_seed=SAMPLE_SEED,
                 trained_parameters=0, source_tx_reads=0, source_v_reads=0, target_reads=0,
                 comparison='oracle IQ pair supplied only to diagnostic projection',
                 passes=joint_capacity(views), preparation_seconds=prepared - start,
                 screening_seconds=time.monotonic() - prepared, views=views)
    root = Path(rt['run_root']) / dataset
    training.write_atomic(root / 'screen.json', proof)
    print('UNIFIED_PROJECTION_SOURCE_SCREENED', dataset, proof['passes'], flush=True)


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
