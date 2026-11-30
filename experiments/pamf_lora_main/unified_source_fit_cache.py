"""Materialize the shared deterministic source fit pairs and frozen soft targets."""

import argparse
from functools import partial
import os
from pathlib import Path
import time

import numpy as np
import torch

from experiments.cric_dura_comparison.io import read
from experiments.pamf_lora_main import unified_continuous_recovery_screen as previous
from experiments.pamf_lora_main import unified_input_restorer_screen as source_io
from experiments.pamf_lora_main import unified_phase_feedback_train as training
from experiments.pamf_lora_main import unified_window_identity_screen as identity
from experiments.pamf_lora_main import unified_window_restorer_screen as window_screen
from experiments.pamf_lora_main.dura_real_gain_fit import as_complex
from experiments.pamf_lora_main.shared_practical_urban_run import source_teacher


MODULE = 'experiments.pamf_lora_main.unified_source_fit_cache'
RUN = '20261130-phase1-unified-source-fit-cache-s2026113307-r01'
GPUS = previous.GPUS
PACKET_SIZE = {'lora': 8192, 'wisig': 256}
FIT_COUNT = 2560
KEYS = ('clean', 'received', 'clean_logits', 'received_logits')


def source_contract(runtime, dataset):
    return dict(run=RUN, dataset=dataset, role='U_s', packets=FIT_COUNT, width=PACKET_SIZE[dataset],
                readout_batch=previous.BATCH[dataset], frozen_sources=runtime['frozen_sources'])


def read_fit_payload(path, contract, ids, device):
    data = torch.load(path, map_location='cpu', weights_only=True)
    expected_ids = torch.tensor(ids.tolist(), dtype=torch.long)
    if data['contract'] != contract or not torch.equal(data['physical_ids'], expected_ids):
        raise ValueError('Source cache contract or physical order differs')
    n, width = contract['packets'], contract['width']
    clean, received, clean_logits, received_logits = (data[key] for key in KEYS)
    if (clean.shape != (n, width) or received.shape != clean.shape
            or clean.dtype != torch.complex64 or received.dtype != torch.complex64
            or clean_logits.ndim != 2 or clean_logits.shape[0] != n or clean_logits.shape[1] < 2
            or received_logits.shape != clean_logits.shape
            or clean_logits.dtype != torch.float32 or received_logits.dtype != torch.float32):
        raise ValueError('Source cache tensors differ from the registered fit')
    return tuple(data[key].to(device) for key in KEYS)


def load_fit(runtime, dataset, ids, device):
    folder = Path(runtime['project']) / 'runs' / RUN / dataset
    receipt = read(folder / 'cache.json')
    if receipt.get('status') != 'CACHE_READY' or not receipt.get('exact_readback'):
        raise ValueError('Expected the verified immutable source fit payload')
    return read_fit_payload(folder / 'fit.pt', source_contract(runtime, dataset), ids, device)


@torch.no_grad()
def worker(runtime, dataset):
    rt = read(runtime)
    if rt['run_id'] != RUN or os.environ.get('CUDA_VISIBLE_DEVICES') != str(GPUS[dataset]):
        raise ValueError('Expected the source-cache worker')
    started = time.monotonic()
    source, ids, spawn_paths = window_screen.source_with_spawn_path(rt, dataset)
    fit, _ = previous.fit_and_used(np.asarray(ids))
    if len(fit) != FIT_COUNT:
        raise ValueError('Registered source fit count differs')
    packets = source_io.packet_arrays(source, fit, dataset)
    practical = window_screen.fit_observations(packets, fit, dataset, spawn_imports=spawn_paths)
    clean, received = source_io.unit_iq(packets), as_complex(practical)
    observed = time.monotonic()
    teacher = source_teacher(rt, dataset)
    clean_logits, received_logits = identity.source_references(teacher, clean, received, previous.BATCH[dataset])
    originals = (clean, received, clean_logits, received_logits)
    if not all(bool(tensor.isfinite().all()) for tensor in originals):
        raise FloatingPointError('Nonfinite cached source inputs')
    scored = time.monotonic()
    folder = Path(rt['run_root']) / dataset
    path = folder / 'fit.pt'
    contract = source_contract(rt, dataset)
    payload = {key: tensor.cpu() for key, tensor in zip(KEYS, originals, strict=True)}
    payload.update(contract=contract, physical_ids=torch.tensor(fit.tolist(), dtype=torch.long))
    with path.open('xb') as stream:
        torch.save(payload, stream)
    del payload
    written = time.monotonic()
    actual = read_fit_payload(path, contract, fit, clean.device)
    torch.cuda.synchronize()
    loaded = time.monotonic()
    if not all(torch.equal(left, right) for left, right in zip(originals, actual, strict=True)):
        raise ValueError('Cached source tensors differ from the generated inputs')
    receipt = dict(status='CACHE_READY', dataset=dataset, source_role='U_s', packets=len(fit),
                   code_commit=rt['code_commit'], exact_readback=True,
                   observed_seconds=observed-started, teacher_seconds=scored-observed,
                   write_seconds=written-scored, load_seconds=loaded-written, file_bytes=path.stat().st_size,
                   source_tx_reads=0, source_v_reads=0, target_reads=0)
    training.write_atomic(folder / 'cache.json', receipt)
    print('UNIFIED_SOURCE_CACHE_READY', dataset, flush=True)


def dispatch(runtime):
    root = window_screen.run_workers(runtime, run=RUN, module=MODULE, gpus=GPUS)
    receipts = [read(root / name / 'cache.json') for name in GPUS]
    if any(row['status'] != 'CACHE_READY' or not row['exact_readback'] for row in receipts):
        raise ValueError('Incomplete source cache payloads')
    training.write_atomic(root / 'state.json', dict(status='COMPLETE', cache_ready=True))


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
    handlers = dict(dispatch=dispatch, worker=worker, publish=partial(window_screen.publish, run=RUN, module=MODULE))
    handlers[action](**args)
