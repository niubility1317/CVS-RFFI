"""Identify source timing and phase bottlenecks in a frozen common synchronizer."""

import argparse
from functools import partial
import os
from pathlib import Path
import time

import numpy as np
import torch

from experiments.cric_dura_comparison.io import read
from experiments.pamf_lora_main import unified_input_restorer_screen as source_io
from experiments.pamf_lora_main import unified_phase_feedback_train as training
from experiments.pamf_lora_main import unified_sync_gain_screen as frozen
from experiments.pamf_lora_main import unified_window_alignment_probe as alignment
from experiments.pamf_lora_main import unified_window_projection_probe as projection
from experiments.pamf_lora_main import unified_window_restorer_screen as window_screen
from experiments.pamf_lora_main.shared_practical_urban_run import source_teacher
from experiments.pamf_lora_main.unified_sync_gain_model import UnifiedSyncGainRestorer, advance, undo_ramp


MODULE = 'experiments.pamf_lora_main.unified_sync_component_probe'
RUN = '20261130-phase1-unified-sync-component-source-s2026113251-r01'
PARENT_COMMIT = 'e677ae31394a51ef0531da1a436d590613318ff0'
GPUS = frozen.GPUS
BRANCHES = ('raw', 'learned', 'learned_no_phase', 'learned_ungated_phase',
            'learned_timing_paired_phase', 'paired_timing_learned_phase', 'paired')


def load_model(project, dataset, device):
    folder = project / 'runs' / frozen.RUN / dataset
    proof = read(folder / 'fit.json')
    required = dict(status='SOURCE_FROZEN', dataset=dataset, architecture='UnifiedSyncGainRestorer',
                    code_commit=PARENT_COMMIT, seed=frozen.SEED, fit_source_u=window_screen.FIT_COUNT,
                    steps_sync=frozen.STEPS_SYNC, steps_gain=frozen.STEPS_GAIN, recognizer_trained=False,
                    source_tx_reads=0, source_v_reads=0, target_reads=0)
    if any(proof.get(key) != value for key, value in required.items()):
        raise ValueError('Frozen synchronization source contract differs')
    weights = torch.load(folder / 'model.pt', map_location=device, weights_only=True)
    if proof != weights['proof']:
        raise ValueError('Frozen checkpoint and source proof disagree')
    model = UnifiedSyncGainRestorer().to(device)
    model.load_state_dict(weights['model'], strict=True)
    return model.eval().requires_grad_(False)


def angle(vector):
    return torch.atan2(vector[..., 1], vector[..., 0])


def variants(model, ref, raw, _window):
    timing, ramp, vector = model.sync(raw)
    pred_delay, pred_ramp, pred_phase = model.sync.decode(timing, ramp, vector)
    actual_delay, actual_ramp, actual_phase = frozen.paired_calibration(ref, raw)
    conditional_phase = frozen.paired_phase(ref, raw, pred_delay, pred_ramp)
    cases = (
        (pred_delay, pred_ramp, pred_phase),
        (pred_delay, pred_ramp, torch.zeros_like(pred_phase)),
        (pred_delay, pred_ramp, angle(vector)),
        (pred_delay, pred_ramp, angle(conditional_phase)),
        (actual_delay, actual_ramp, pred_phase),
        (actual_delay, actual_ramp, angle(actual_phase)),
    )
    outputs = (raw, *(advance(undo_ramp(raw, cycles, phase), delay, keep=raw)
                      for delay, cycles, phase in cases))
    return outputs, actual_delay, actual_ramp


@torch.no_grad()
def worker(runtime, dataset):
    rt = read(runtime)
    if rt['run_id'] != RUN or os.environ.get('CUDA_VISIBLE_DEVICES') != str(GPUS[dataset]):
        raise ValueError('Expected the registered synchronization component worker')
    started = time.monotonic()
    source, ids, spawn_paths = window_screen.source_with_spawn_path(rt, dataset)
    _, score = frozen.partition(np.asarray(ids))
    packets = source_io.packet_arrays(source, score, dataset)
    practical = projection.screening_views(packets, score, dataset, spawn_paths)
    clean = source_io.unit_iq(packets)
    teacher = source_teacher(rt, dataset)
    batch = window_screen.BATCH[dataset]
    model = load_model(Path(rt['project']), dataset, clean.device)
    labels, sure = projection.decision_reference(teacher, clean, batch)
    measure = partial(alignment.measure, output_waveforms=partial(variants, model), branches=BRANCHES)
    high = practical['practical_high']
    measure(teacher, clean[:batch], high[:batch], labels[:batch], sure[:batch], batch)
    print('UNIFIED_SYNC_COMPONENT_REAL_SOURCE_SMOKE', dataset, 'PASS', flush=True)
    prepared = time.monotonic()
    views = {name: measure(teacher, clean, received, labels, sure, batch)
             for name, received in {'clean': clean, **practical}.items()}
    proof = dict(status='SOURCE_SCREENED', dataset=dataset, source_role='U_s', packets=len(score),
                 code_commit=rt['code_commit'], matched_source_run=frozen.RUN, frozen_parent_commit=PARENT_COMMIT,
                 trained_parameters=0, source_tx_reads=0, source_v_reads=0, target_reads=0, passes=False,
                 preparation_seconds=prepared-started, screening_seconds=time.monotonic()-prepared, views=views)
    training.write_atomic(Path(rt['run_root']) / dataset / 'screen.json', proof)
    print('UNIFIED_SYNC_COMPONENT_SOURCE_SCREENED', dataset, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    tools = parser.add_subparsers(dest='action', required=True)
    for name in ('dispatch', 'worker'):
        command = tools.add_parser(name)
        command.add_argument('runtime', type=Path)
        if name == 'worker':
            command.add_argument('dataset', choices=tuple(GPUS))
    command = tools.add_parser('publish')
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
