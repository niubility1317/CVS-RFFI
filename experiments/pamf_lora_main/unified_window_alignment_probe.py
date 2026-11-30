"""Separate bulk phase and timing mismatch from bounded source IQ repair."""

import argparse
from functools import partial
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from experiments.cric_dura_comparison.io import read
from experiments.pamf_lora_main import unified_input_restorer_screen as source_io
from experiments.pamf_lora_main import unified_phase_feedback_source_probe as metrics
from experiments.pamf_lora_main import unified_phase_feedback_train as training
from experiments.pamf_lora_main import unified_window_projection_probe as projection
from experiments.pamf_lora_main import unified_window_restorer_screen as window_screen
from experiments.pamf_lora_main.shared_practical_urban_run import source_teacher
from experiments.pamf_lora_main.unified_window_restorer import WINDOW, overlap_spectrum, window_spectrum


MODULE = 'experiments.pamf_lora_main.unified_window_alignment_probe'
RUN = '20261130-phase1-unified-window-alignment-source-s2026113203-r01'
GPUS = {'lora': 3, 'wisig': 5}
MAX_SHIFT = 8
MAX_CYCLES = 8
BRANCHES = ('raw', 'clean_phase', 'clean_ramp', 'clean_shift_ramp', 'joint_original',
            'joint_phase', 'joint_ramp', 'joint_shift_ramp')


def signed_grid(limit, device):
    magnitudes = torch.arange(1, limit + 1, device=device)
    return torch.cat((magnitudes.new_zeros(1), torch.stack((magnitudes, -magnitudes), dim=1).flatten()))


def rotate(reference, complex_dot, cycles):
    phase = 2 * math.pi * cycles[:, None] * torch.arange(reference.shape[-1], device=reference.device,
                                                        dtype=reference.real.dtype) / reference.shape[-1]
    phase = phase + complex_dot.angle()[:, None]
    return reference * torch.polar(torch.ones_like(phase), phase)


def aligned_replays(reference, received, *, max_shift=MAX_SHIFT):
    """Fit unit phase, a phase ramp, and a zero-padded shift plus phase ramp."""
    n = reference.shape[-1]
    lags = signed_grid(max_shift, reference.device)
    cycles = signed_grid(MAX_CYCLES, reference.device)
    shifts = F.pad(reference, (max_shift, max_shift)).unfold(-1, n, 1)[:, max_shift - lags, :]
    cross = torch.fft.fft(shifts.conj() * received[:, None, :], dim=-1)[..., cycles.remainder(n)]
    energy = shifts.abs().square().sum(-1).clamp_min(1.e-10)
    strength = cross.abs().square() / energy[..., None]
    records = torch.arange(len(received), device=reference.device)
    best_ramp = strength[:, 0, :].argmax(-1)
    best = strength.flatten(1).argmax(-1)
    match_lag, match_ramp = best // len(cycles), best % len(cycles)
    phase = rotate(reference, cross[:, 0, 0], cycles[:1].expand_as(records))
    ramp = rotate(reference, cross[records, 0, best_ramp], cycles[best_ramp])
    shifted = rotate(shifts[records, match_lag], cross[records, match_lag, match_ramp], cycles[match_ramp])
    return (phase, ramp, shifted), lags[match_lag], cycles[match_ramp]


def waveforms(reference, received, window):
    replays, shifts, cycles = aligned_replays(reference, received)
    scale = received.abs().square().mean(-1, keepdim=True).clamp_min(1.e-12).sqrt()
    spectrum = window_spectrum(received / scale, window)
    references = window_spectrum(torch.cat((reference, *replays)) / scale.repeat(4, 1), window)
    spectra = spectrum.repeat(4, 1, 1)
    _, _, masks = projection.bounded_response(references, spectra, projection.BAND)
    edits = overlap_spectrum(spectra * (masks.repeat_interleave(projection.BAND, dim=-1) - 1), window)
    outputs = (received.repeat(4, 1) + scale.repeat(4, 1) * edits).chunk(4)
    return (received, *replays, *outputs), shifts, cycles


@torch.no_grad()
def measure(teacher, clean, received, labels, sure, batch, *, output_waveforms=waveforms, branches=BRANCHES):
    window = torch.hann_window(WINDOW, device=clean.device, dtype=clean.real.dtype).sqrt()
    predictions, raw_errors, clean_errors, shifts, cycles = [], [], [], [], []
    for ref, raw in zip(clean.split(batch), received.split(batch), strict=True):
        outputs, lag, ramp = output_waveforms(ref, raw, window)
        logits = teacher(torch.cat(outputs)).unflatten(0, (len(branches), len(raw)))
        waves = torch.stack(outputs)
        power = ref.abs().square().mean(-1).clamp_min(1.e-8)
        ref_nmse = (waves - ref).abs().square().mean(-1) / power
        raw_nmse = (waves - raw).abs().square().mean(-1) / power
        if not bool(logits.isfinite().all() & ref_nmse.isfinite().all() & raw_nmse.isfinite().all()):
            raise FloatingPointError('Nonfinite source alignment output')
        predictions.append(np.asarray(logits.argmax(2).tolist(), dtype=np.int64))
        raw_errors.append(np.asarray(raw_nmse.tolist(), dtype=np.float32))
        clean_errors.append(np.asarray(ref_nmse.tolist(), dtype=np.float32))
        shifts.extend(lag.tolist())
        cycles.extend(ramp.tolist())
    decisions = np.concatenate(predictions, axis=1)
    raw_errors = np.concatenate(raw_errors, axis=1)
    clean_errors = np.concatenate(clean_errors, axis=1)
    include = np.ones(len(labels), dtype=bool)
    results = {}
    for name, guess, raw_error, clean_error in zip(branches, decisions, raw_errors, clean_errors, strict=True):
        results[name] = dict(all=metrics.matched_counts(labels, decisions[0], guess, include),
                             high_confidence=metrics.matched_counts(labels, decisions[0], guess, sure),
                             median_nmse_to_received=float(np.median(raw_error)),
                             median_nmse_to_clean=float(np.median(clean_error)))
    return dict(rows=results, nonzero_shift=int(np.count_nonzero(shifts)),
                nonzero_ramp=int(np.count_nonzero(cycles)),
                median_abs_shift=float(np.median(np.abs(shifts))), median_abs_cycles=float(np.median(np.abs(cycles))),
                shift_counts={str(k): shifts.count(k) for k in sorted(set(shifts))})


def improved(views):
    def net(scene):
        result = views[scene]['rows']['joint_ramp']['all']
        return result['recovered'] - result['lost']
    return net('practical_low_urban') >= 6 and net('practical_high') >= 0 and net('clean') >= -2


@torch.no_grad()
def worker(runtime, dataset):
    rt = read(runtime)
    if rt['run_id'] != RUN or os.environ.get('CUDA_VISIBLE_DEVICES') != str(GPUS[dataset]):
        raise ValueError('Expected the registered paired-source alignment worker')
    start = time.monotonic()
    source, ids, spawn_imports = window_screen.source_with_spawn_path(rt, dataset)
    ids = projection.partition(np.asarray(ids))
    packets = source_io.packet_arrays(source, ids, dataset)
    practical = projection.screening_views(packets, ids, dataset, spawn_imports)
    teacher = source_teacher(rt, dataset)
    clean = source_io.unit_iq(packets)
    batch = window_screen.BATCH[dataset]
    labels, sure = projection.decision_reference(teacher, clean, batch)
    high = practical['practical_high']
    measure(teacher, clean[:batch], high[:batch], labels[:batch], sure[:batch], batch)
    print('UNIFIED_ALIGNMENT_REAL_SOURCE_SMOKE', dataset, 'PASS', flush=True)
    prepared = time.monotonic()
    views = {view: measure(teacher, clean, values, labels, sure, batch)
             for view, values in {'clean': clean, **practical}.items()}
    result = dict(status='SOURCE_SCREENED', dataset=dataset, source_role='U_s', packets=len(labels),
                  code_commit=rt['code_commit'], trained_parameters=0, source_tx_reads=0,
                  source_v_reads=0, target_reads=0, sample_seed=projection.SAMPLE_SEED,
                  matched_projection_panel=projection.RUN, passes=improved(views),
                  preparation_seconds=prepared-start, screening_seconds=time.monotonic()-prepared, views=views)
    training.write_atomic(Path(rt['run_root']) / dataset / 'screen.json', result)
    print('UNIFIED_ALIGNMENT_SOURCE_SCREENED', dataset, result['passes'], flush=True)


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
