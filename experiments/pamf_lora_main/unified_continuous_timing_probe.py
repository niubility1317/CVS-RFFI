"""Separate fractional resampling from the position of a frozen timing edit."""

import argparse
from functools import partial
import os
from pathlib import Path
import time

import numpy as np
import torch

from experiments.cric_dura_comparison.io import read
from experiments.pamf_lora_main import unified_continuous_recovery_screen as parent
from experiments.pamf_lora_main import unified_input_restorer_screen as source_io
from experiments.pamf_lora_main import unified_packet_selector_screen as metrics
from experiments.pamf_lora_main import unified_phase_feedback_train as training
from experiments.pamf_lora_main import unified_window_projection_probe as projection
from experiments.pamf_lora_main import unified_window_restorer_screen as window_screen
from experiments.pamf_lora_main.shared_practical_urban_run import source_teacher
from experiments.pamf_lora_main.unified_continuous_recovery_model import UnifiedContinuousRestorer, fractional_advance
from experiments.pamf_lora_main.unified_sync_gain_model import advance


MODULE = 'experiments.pamf_lora_main.unified_continuous_timing_probe'
RUN = '20261130-phase1-unified-fractional-timing-source-s2026113289-r01'
PARENT_COMMIT = '9355cecd18e700cb3f634891fc65105f6894c321'
GPUS = parent.GPUS
READOUTS = ('raw', 'fractional', 'round', 'original_clock', 'full_integer')


def load_model(project, dataset, device):
    folder = project / 'runs' / parent.RUN / dataset
    proof = read(folder / 'fit.json')
    required = dict(status='SOURCE_FROZEN', dataset=dataset, architecture='UnifiedContinuousRestorer',
                    code_commit=PARENT_COMMIT, seed=parent.SEED, steps=parent.STEPS,
                    batch=parent.BATCH[dataset], fit_source_u=2560, parameters=56513, trained_parameters=21763,
                    recognizer_trained=False, source_tx_reads=0, source_v_reads=0, target_reads=0)
    if any(proof.get(key) != value for key, value in required.items()):
        raise ValueError('Frozen continuous recovery provenance differs')
    payload = torch.load(folder / 'model.pt', map_location=device, weights_only=True)
    if payload['proof'] != proof:
        raise ValueError('Frozen continuous weights and source record disagree')
    model = UnifiedContinuousRestorer().to(device)
    model.load_state_dict(payload['model'], strict=True)
    return model.eval().requires_grad_(False)


def variants(model, received):
    basis = model.basis(received)
    output, offset = model.before_shift(basis, *model.strength(basis.profile, basis.sync_state))
    candidates = torch.stack((
        received,
        fractional_advance(output, offset, received),
        advance(output, offset.round().long(), keep=received),
        output,
        advance(output, basis.delay, keep=received),
    ), dim=1)
    return candidates, offset, basis.delay


@torch.no_grad()
def compare(model, teacher, clean, received, batch):
    labels, predictions, offsets, complete = [], [], [], []
    for ref, raw in zip(clean.split(batch), received.split(batch), strict=True):
        candidate, offset, delay = variants(model, raw)
        expected, actual = metrics.route_logits(teacher, ref, candidate)
        if not bool(expected.isfinite().all() & actual.isfinite().all()):
            raise FloatingPointError('Nonfinite frozen timing readout')
        labels.append(expected.argmax(1))
        predictions.append(actual.argmax(-1))
        offsets.append(offset)
        complete.append(delay)
    correct = torch.cat(predictions) == torch.cat(labels)[:, None]
    raw = correct[:, 0]
    offset = torch.cat(offsets)
    delay = torch.cat(complete)
    return dict(candidates={name: metrics.counts(raw, column)
                            for name, column in zip(READOUTS, correct.unbind(1), strict=True)},
                moving=int((delay != 0).sum()), median_abs_offset=float(offset.abs().median()),
                fractional_count=int(((offset - offset.round()).abs() > 1.e-5).sum()),
                nominal_median_abs_offset=float(delay.abs().float().median()))


@torch.no_grad()
def worker(runtime, dataset):
    rt = read(runtime)
    if rt['run_id'] != RUN or os.environ.get('CUDA_VISIBLE_DEVICES') != str(GPUS[dataset]):
        raise ValueError('Expected the registered fractional-timing worker')
    started = time.monotonic()
    source, ids, spawn_paths = window_screen.source_with_spawn_path(rt, dataset)
    _, score = parent.partition(np.asarray(ids))
    packets = source_io.packet_arrays(source, score, dataset)
    practical = projection.screening_views(packets, score, dataset, spawn_paths)
    clean = source_io.unit_iq(packets)
    teacher = source_teacher(rt, dataset)
    batch = parent.BATCH[dataset]
    model = load_model(Path(rt['project']), dataset, clean.device)
    actual = practical['practical_high'][:batch]
    cands, _, _ = variants(model, actual)
    if not torch.equal(cands[:, 1], model(actual)):
        raise ValueError('Frozen production inference differs from the fractional readout')
    compare(model, teacher, clean[:batch], actual, batch)
    print('UNIFIED_FRACTIONAL_REAL_SOURCE_SMOKE', dataset, 'PASS', flush=True)
    prepared = time.monotonic()
    views = {name: compare(model, teacher, clean, received, batch)
             for name, received in {'clean': clean, **practical}.items()}
    result = dict(status='SOURCE_SCREENED', dataset=dataset, source_role='U_s', packets=len(score),
                  code_commit=rt['code_commit'], matched_source_run=parent.RUN, frozen_parent_commit=PARENT_COMMIT,
                  trained_parameters=0, source_tx_reads=0, source_v_reads=0, target_reads=0, passes=False,
                  preparation_seconds=prepared-started, screening_seconds=time.monotonic()-prepared, views=views)
    training.write_atomic(Path(rt['run_root']) / dataset / 'screen.json', result)
    print('UNIFIED_FRACTIONAL_SOURCE_SCREENED', dataset, flush=True)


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
