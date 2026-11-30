"""Materialize lawful physical references and their common synchronization factors."""

import argparse
from functools import partial
import os
from pathlib import Path
import time

import numpy as np
import torch

from experiments.cric_dura_comparison.io import read
from experiments.pamf_lora_main import unified_expert_mechanism_probe as experts
from experiments.pamf_lora_main import unified_source_fit_cache as fit
from experiments.pamf_lora_main.unified_sync_gain_model import advance, undo_ramp
from experiments.pamf_lora_main.unified_sync_gain_screen import paired_calibration


MODULE = 'experiments.pamf_lora_main.unified_physical_source_cache'
RUN = '20261201-phase1-unified-physical-source-cache-s2026120141-r01'
GPUS, BATCH, joint = experts.GPUS, experts.BATCH, experts.joint
EXPERT_RUNS = {'lora': experts.LORA_GAIN, 'wisig': experts.WISIG_PARENT}
KEYS = ('expert', 'delay', 'cycles', 'phase_vector', 'expert_logits', 'sync_logits')


def contract(runtime, dataset):
    return dict(fit.source_contract(runtime, dataset), physical_run=RUN, expert=EXPERT_RUNS[dataset])


def align(received, delay, cycles, phase_vector):
    phase = torch.atan2(phase_vector[:, 1], phase_vector[:, 0])
    return advance(undo_ramp(received, cycles, phase), delay, keep=received)


def read_payload(path, expected, ids, device):
    payload = torch.load(path, map_location='cpu', weights_only=True)
    if payload['contract'] != expected or not torch.equal(payload['ids'], torch.tensor(ids.tolist(), dtype=torch.long)):
        raise ValueError('Physical source cache contract or packet order differs')
    expert, delay, cycles, phase, expert_logits, sync_logits = (payload[k] for k in KEYS)
    n = len(ids)
    if (expert.shape != (n, expected['width']) or expert.dtype != torch.complex64
            or delay.shape != (n,) or delay.dtype != torch.long or cycles.shape != (n,) or cycles.dtype != torch.long
            or phase.shape != (n, 2) or phase.dtype != torch.float32
            or expert_logits.ndim != 2 or expert_logits.shape[0] != n or expert_logits.shape != sync_logits.shape
            or expert_logits.dtype != torch.float32 or sync_logits.dtype != torch.float32):
        raise ValueError('Physical reference tensor shape or type differs')
    return tuple(payload[k].to(device) for k in KEYS)


def load_reference(runtime, dataset, ids, device):
    folder = Path(runtime['project']) / 'runs' / RUN / dataset
    proof = read(folder / 'cache.json')
    if proof.get('status') != 'CACHE_READY' or not proof.get('exact_readback'):
        raise ValueError('Expected the verified physical source reference')
    return read_payload(folder / 'physical.pt', contract(runtime, dataset), ids, device)


@torch.no_grad()
def worker(runtime, dataset):
    rt = read(runtime)
    if rt['run_id'] != RUN or os.environ.get('CUDA_VISIBLE_DEVICES') != str(GPUS[dataset]):
        raise ValueError('Expected the registered physical source cache worker')
    started = time.monotonic()
    source, ids, _ = joint.window_screen.source_with_spawn_path(rt, dataset)
    physical, _ = fit.previous.fit_and_used(np.asarray(ids))
    _, raw, clean_logits, raw_logits = fit.load_fit(rt, dataset, physical, torch.device('cuda'))
    expert = experts.load_expert(rt, dataset, source, ids)
    teacher = joint.source_teacher(rt, dataset)
    batch = BATCH[dataset]
    tensors, distances = [], []
    for i, received in enumerate(raw.split(batch)):
        target = expert(received)
        if target.shape != received.shape or target.dtype != torch.complex64 or not bool(target.isfinite().all()):
            raise ValueError('Expected finite native physical reference IQ')
        delay, cycles, phase = paired_calibration(target, received)
        corrected = align(received, delay, cycles, phase)
        logits, sync_scores = teacher(torch.cat((target, corrected))).chunk(2)
        if i == 0:
            if not all(bool(x.isfinite().all()) for x in (phase, logits, sync_scores)):
                raise FloatingPointError('Expected finite real-source alignment and score smoke')
            print('UNIFIED_PHYSICAL_SOURCE_SMOKE', dataset, 'PASS', flush=True)
        tensors.append((target, delay, cycles, phase, logits, sync_scores))
        normalized = target / experts.rms(target) * experts.rms(received)
        power = received.abs().square().mean(1).clamp_min(1.e-8)
        distances.append(torch.stack(((received-normalized).abs().square().mean(1)/power,
                                      (corrected-normalized).abs().square().mean(1)/power), dim=1))
    originals = tuple(torch.cat(parts) for parts in zip(*tensors, strict=True))
    if not all(bool(value.isfinite().all()) for value in originals):
        raise FloatingPointError('Nonfinite physical source cache')
    elapsed_compute = time.monotonic()
    root = Path(rt['run_root']) / dataset
    path = root / 'physical.pt'
    meta = contract(rt, dataset)
    body = dict(zip(KEYS, (t.cpu() for t in originals), strict=True))
    with path.open('xb') as stream:
        torch.save(dict(body, contract=meta, ids=torch.tensor(physical.tolist(), dtype=torch.long)), stream)
    written = time.monotonic()
    actual = read_payload(path, meta, physical, raw.device)
    if not all(torch.equal(a, b) for a, b in zip(originals, actual, strict=True)):
        raise ValueError('Physical source targets differ on verified readback')
    loaded = time.monotonic()

    reference = clean_logits.argmax(1)
    predictions = (raw_logits.argmax(1), originals[-2].argmax(1), originals[-1].argmax(1))
    error = torch.cat(distances)
    phase_degrees = torch.rad2deg(torch.atan2(originals[3][:, 1], originals[3][:, 0]).abs())
    coherence = originals[3].norm(dim=1)
    summaries = {}
    scenes = joint.window_screen.VIEWS[1:]
    for i, scene in enumerate(scenes):
        here = slice(i, None, len(scenes))
        labels = reference[here]
        direct, complete, synchronized = (column[here] == labels for column in predictions)
        before, after = error[here].median(dim=0).values.tolist()
        summaries[scene] = dict(packets=len(labels), raw_matches=int(direct.sum()),
            expert=joint.metrics.counts(direct, complete), synchronized=joint.metrics.counts(direct, synchronized),
            median_relative_error_before=before, median_relative_error_after=after,
            median_shift=float(originals[1][here].float().median()),
            median_absolute_cycles=float(originals[2][here].abs().float().median()),
            median_absolute_phase_degrees=float(phase_degrees[here].median()),
            median_coherence=float(coherence[here].median()))
    proof = dict(status='CACHE_READY', code_commit=rt['code_commit'], dataset=dataset, source_role='U_s',
                 expert=EXPERT_RUNS[dataset], fit_cache=fit.RUN, packets=len(physical), exact_readback=True,
                 source_tx_reads=0, source_v_reads=0, target_reads=0, bytes=path.stat().st_size,
                 generation_seconds=elapsed_compute-started, write_seconds=written-elapsed_compute,
                 load_seconds=loaded-written, views=summaries)
    joint.training.write_atomic(root / 'cache.json', proof)
    print('UNIFIED_PHYSICAL_SOURCE_CACHE_READY', dataset, flush=True)


def dispatch(runtime):
    root = joint.window_screen.run_workers(runtime, run=RUN, module=MODULE, gpus=GPUS)
    rows = [read(root / side / 'cache.json') for side in GPUS]
    if any(row['status'] != 'CACHE_READY' or not row['exact_readback'] for row in rows):
        raise ValueError('Incomplete physical source caches')
    joint.training.write_atomic(root / 'state.json', dict(status='COMPLETE', cache_ready=True))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    for name in ('dispatch', 'worker'):
        parser_cmd = commands.add_parser(name)
        parser_cmd.add_argument('runtime', type=Path)
        if name == 'worker':
            parser_cmd.add_argument('dataset', choices=tuple(GPUS))
    pub = commands.add_parser('publish')
    for name in ('repo', 'output', 'context', 'ssh-config'):
        pub.add_argument('--'+name, type=Path, required=True)
    args = vars(parser.parse_args())
    action = args.pop('action')
    publish = partial(joint.window_screen.publish, run=RUN, module=MODULE)
    {'dispatch': dispatch, 'worker': worker, 'publish': publish}[action](**args)
