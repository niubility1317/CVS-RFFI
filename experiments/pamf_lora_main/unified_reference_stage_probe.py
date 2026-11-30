"""Measure where the lawful physical references gain agreement on the same source packets."""

import argparse
from functools import partial
import os
from pathlib import Path
import time

import numpy as np
import torch

from experiments.cric_dura_comparison.io import read
from experiments.pamf_lora_main import unified_physical_cascade_screen as previous
from experiments.pamf_lora_main.dura_real_gain_fit import lora_prior, wisig_reference
from experiments.pamf_restoration.models import complex_iq, pair
from experiments.pamf_uncertainty_restore.models import weighted_map


MODULE = 'experiments.pamf_lora_main.unified_reference_stage_probe'
RUN = '20261201-phase1-unified-reference-stage-source-s2026120151-r01'
PARENT_COMMIT = '10ef25a08cc708dc3f21f8e97c91285a5c58239b'
GPUS, BATCH, joint = previous.GPUS, previous.BATCH, previous.joint
LORA_STAGES = ('raw', 'anchor', 'full')
WISIG_STAGES = ('raw', 'anchor', 'anchor_map', 'unroll1', 'unroll2', 'full')


def source_readout(runtime, dataset, source, ids):
    project = Path(runtime['project'])
    if dataset == 'lora':
        original, contract, model = lora_prior(project)
        if len(original) != len(source) or contract['counts']['U_s'] != len(ids):
            raise ValueError('Expected the same LoRa source U contract')
        return LORA_STAGES, lambda raw: (raw, model(raw, coarse_only=True), model(raw))

    _, registered_ids, model = wisig_reference(project, runtime['frozen_sources'])
    if not np.array_equal(np.asarray(registered_ids), np.asarray(ids)):
        raise ValueError('Expected the same WiSig source U contract and physical order')

    def readout(raw):
        stages, variance, action, base = model.stage_outputs(pair(raw))
        anchor = complex_iq(base)
        physical = weighted_map(action, raw, anchor, variance, initial=anchor, steps=2)
        first, second, final = (complex_iq(value) for value in stages)
        return raw, anchor, physical, first, second, final

    return WISIG_STAGES, readout


def paired_stage_counts(clean, predictions, names):
    hits = predictions == clean[:, None]
    return {name: dict(from_raw=joint.metrics.counts(hits[:, 0], current),
                       from_anchor=joint.metrics.counts(hits[:, 1], current))
            for name, current in zip(names, hits.unbind(1), strict=True)}


@torch.no_grad()
def evaluate(readout, names, teacher, views, batch):
    predictions, edits = {}, {}
    for scene, observed in views.items():
        scores, moves = [], []
        for raw in observed.split(batch):
            states = readout(raw)
            valid = len(states) == len(names) and all(
                state.shape == raw.shape and state.dtype == raw.dtype and bool(state.isfinite().all())
                for state in states)
            if not valid or not torch.equal(states[0], raw):
                raise ValueError('Expected ordered native reference IQ and an exact raw readout')
            logits = teacher(torch.cat(states))
            if not bool(logits.isfinite().all()):
                raise FloatingPointError('Nonfinite reference-stage recognition')
            scores.append(logits.argmax(1).reshape(len(names), len(raw)).t())
            scale = previous.rms(raw).squeeze(1)
            moves.append(torch.stack([previous.rms(state-raw).squeeze(1)/scale for state in states[1:]], dim=1))
        predictions[scene] = torch.cat(scores)
        edits[scene] = dict(zip(names[1:], torch.cat(moves).median(dim=0).values.tolist(), strict=True))
    clean = predictions['clean'][:, 0]
    return {scene: dict(candidates=paired_stage_counts(clean, values, names), median_edit_rms=edits[scene])
            for scene, values in predictions.items()}


def verify_parent(results, parent):
    if results.keys() != parent['views'].keys():
        raise ValueError('Source scenarios differ from the matched parent')
    for scene, result in results.items():
        original = parent['views'][scene]['candidates']
        candidates = result['candidates']
        if (candidates['raw']['from_raw'] != original['raw']
                or candidates['full']['from_raw'] != original['physical_expert']):
            raise ValueError('Raw or complete reference disagrees with the matched source panel')


@torch.no_grad()
def worker(runtime, dataset):
    rt = read(runtime)
    if rt['run_id'] != RUN or os.environ.get('CUDA_VISIBLE_DEVICES') != str(GPUS[dataset]):
        raise ValueError('Expected the registered reference-stage worker')
    started = time.monotonic()
    original = read(Path(rt['project']) / 'runs' / previous.RUN / dataset / 'screen.json')
    expected = dict(status='SOURCE_SCREENED', code_commit=PARENT_COMMIT, dataset=dataset, packets=256,
                    source_role='U_s', source_tx_reads=0, source_v_reads=0, target_reads=0)
    if any(original.get(key) != value for key, value in expected.items()):
        raise ValueError('Expected the same frozen parent source screen')
    source, ids, spawn = joint.window_screen.source_with_spawn_path(rt, dataset)
    _, held = previous.partition(np.asarray(ids))
    names, readout = source_readout(rt, dataset, source, ids)
    teacher = joint.source_teacher(rt, dataset)
    packets = joint.source_io.packet_arrays(source, held, dataset)
    clean = joint.source_io.unit_iq(packets)
    probe = readout(clean[:2])
    if (not all(x.shape == clean[:2].shape and x.dtype == clean.dtype for x in probe)
            or not bool(teacher(probe[-1]).isfinite().all())):
        raise ValueError('Invalid real-source reference checkpoint smoke')
    print('UNIFIED_REFERENCE_STAGE_REAL_SOURCE_SMOKE', dataset, 'PASS', flush=True)
    views = {'clean': clean, **joint.projection.screening_views(packets, held, dataset, spawn)}
    prepared = time.monotonic()
    results = evaluate(readout, names, teacher, views, BATCH[dataset])
    verify_parent(results, original)
    summary = dict(status='SOURCE_DIAGNOSTIC', dataset=dataset, code_commit=rt['code_commit'],
                   platform_parent=previous.RUN, source_role='U_s', packets=len(held), parent_counts_match=True,
                   source_tx_reads=0, source_v_reads=0, target_reads=0, optimizer_steps=0,
                   preparation_seconds=prepared-started, scoring_seconds=time.monotonic()-prepared, views=results)
    joint.training.write_atomic(Path(rt['run_root']) / dataset / 'diagnostic.json', summary)
    print('UNIFIED_REFERENCE_STAGE_COMPLETE', dataset, flush=True)


def dispatch(runtime):
    root = joint.window_screen.run_workers(runtime, run=RUN, module=MODULE, gpus=GPUS)
    results = [read(root / side / 'diagnostic.json') for side in GPUS]
    if any(result['status'] != 'SOURCE_DIAGNOSTIC' or not result['parent_counts_match'] for result in results):
        raise ValueError('Incomplete reference-stage source diagnostics')
    joint.training.write_atomic(root / 'state.json', dict(status='COMPLETE', diagnostic_ready=True))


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
    publish = partial(joint.window_screen.publish, run=RUN, module=MODULE)
    {'dispatch': dispatch, 'worker': worker, 'publish': publish}[action](**args)
