"""Falsify receive-side timing and oscillator repair using lawful source pairs."""

import argparse
from functools import partial
import math
import os
from pathlib import Path
import time

import numpy as np
import torch

from experiments.cric_dura_comparison.io import read
from experiments.pamf_lora_main import unified_input_restorer_screen as source_io
from experiments.pamf_lora_main import unified_phase_feedback_train as training
from experiments.pamf_lora_main import unified_window_alignment_probe as alignment
from experiments.pamf_lora_main import unified_window_identity_screen as earlier
from experiments.pamf_lora_main import unified_window_projection_probe as projection
from experiments.pamf_lora_main import unified_window_restorer_screen as window_screen
from experiments.pamf_lora_main.shared_practical_urban_run import source_teacher


MODULE = 'experiments.pamf_lora_main.unified_receive_sync_probe'
RUN = '20261130-phase1-unified-receive-sync-source-s2026113231-r01'
SEED = 2026113231
GPUS = {'lora': 3, 'wisig': 5}
MAX_SHIFT = 32
BRANCHES = ('raw', 'advance_4', 'advance_24', 'paired_timing',
            'paired_ramp', 'paired_timing_ramp', 'paired_timing_ramp_phase')


def partition(ids):
    fit, original_window = window_screen.partition(ids)
    _, identity = earlier.partition(ids)
    used = np.concatenate((window_screen.earlier_panels(ids), fit, original_window, projection.partition(ids), identity))
    selected = ids[~np.isin(ids, used)]
    return np.random.default_rng(SEED).choice(selected, projection.COUNT, replace=False)


def advance(iq, offsets, *, keep=None):
    """Advance a packet on its native grid. The caller supplies boundary samples."""
    n = iq.shape[-1]
    positions = torch.arange(n, device=iq.device) + offsets[:, None]
    moved = iq.gather(-1, positions.clamp(0, n - 1))
    return torch.where((positions >= 0) & (positions < n), moved, 0 if keep is None else keep)


def receive_variants(reference, received, _window=None):
    _, delay, cycles = alignment.aligned_replays(reference, received, max_shift=MAX_SHIFT)
    phase = -2 * math.pi * cycles[:, None] * torch.arange(received.shape[-1], device=received.device,
                                                         dtype=received.real.dtype) / received.shape[-1]
    deramped = received * torch.polar(torch.ones_like(phase), phase)
    delayed_reference = advance(reference, -delay)
    phase_dot = (deramped * delayed_reference.conj()).sum(-1)
    intercept = torch.polar(torch.ones_like(phase_dot.real), -phase_dot.angle())
    outputs = (
        received,
        advance(received, torch.full_like(delay, 4), keep=received),
        advance(received, torch.full_like(delay, 24), keep=received),
        advance(received, delay, keep=received),
        deramped,
        advance(deramped, delay, keep=received),
        advance(deramped * intercept[:, None], delay, keep=received),
    )
    return outputs, delay, cycles


def passes(views):
    def net(view):
        row = views[view]['rows']['paired_timing_ramp']['all']
        return row['recovered'] - row['lost']
    return net('practical_low_urban') >= 6 and net('practical_high') >= 0 and net('clean') >= -2


@torch.no_grad()
def worker(runtime, dataset):
    rt = read(runtime)
    if rt['run_id'] != RUN or os.environ.get('CUDA_VISIBLE_DEVICES') != str(GPUS[dataset]):
        raise ValueError('Expected the registered receive-side synchronization diagnostic')
    start = time.monotonic()
    source, source_ids, spawn_imports = window_screen.source_with_spawn_path(rt, dataset)
    ids = partition(np.asarray(source_ids))
    packets = source_io.packet_arrays(source, ids, dataset)
    practical = projection.screening_views(packets, ids, dataset, spawn_imports)
    teacher = source_teacher(rt, dataset)
    clean = source_io.unit_iq(packets)
    batch = window_screen.BATCH[dataset]
    labels, sure = projection.decision_reference(teacher, clean, batch)
    measure = partial(alignment.measure, output_waveforms=receive_variants, branches=BRANCHES)
    high = practical['practical_high']
    measure(teacher, clean[:batch], high[:batch], labels[:batch], sure[:batch], batch)
    print('UNIFIED_RECEIVE_SYNC_REAL_SOURCE_SMOKE', dataset, 'PASS', flush=True)
    prepared = time.monotonic()
    views = {scene: measure(teacher, clean, values, labels, sure, batch)
             for scene, values in {'clean': clean, **practical}.items()}
    result = dict(status='SOURCE_SCREENED', dataset=dataset, source_role='U_s', packets=len(labels),
                  code_commit=rt['code_commit'], trained_parameters=0, source_tx_reads=0,
                  source_v_reads=0, target_reads=0, sample_seed=SEED, passes=passes(views),
                  preparation_seconds=prepared-start, screening_seconds=time.monotonic()-prepared, views=views)
    training.write_atomic(Path(rt['run_root']) / dataset / 'screen.json', result)
    print('UNIFIED_RECEIVE_SYNC_SOURCE_SCREENED', dataset, result['passes'], flush=True)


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
