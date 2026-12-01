"""Time the formal restoration adapter plus the original frozen source recognizer."""

import argparse
import os
from pathlib import Path
import time

import numpy as np
import torch

from experiments.pamf_lora_main import unified_inherited_formal as formal
from experiments.pamf_lora_main import unified_native_speed_probe as speed


RUN = '20261201-phase1-unified-native-e2e-source-s2026120281-r01'
MODULE = 'experiments.pamf_lora_main.unified_native_e2e_probe'
GPUS, BATCH, joint = speed.GPUS, speed.BATCH, speed.joint
read, write = speed.read, speed.write
METHODS = ('original', 'graph')
COUNT, WARMUP, TRIALS = 64, 6, 36


@torch.no_grad()
def evaluate(restorers, teacher, clean, practical, batch):
    proof = {}
    original, graph = (restorers[name] for name in METHODS)
    for name, condition in (('clean', clean), ('practical', practical)):
        mismatches, max_logits = 0, 0.
        for raw in condition.split(batch):
            a, b = teacher(torch.cat((original(raw), graph(raw)))).chunk(2)
            if not bool(a.isfinite().all() & b.isfinite().all()):
                raise FloatingPointError('The frozen source recognition result is nonfinite')
            mismatches += int((a.argmax(1) != b.argmax(1)).sum())
            max_logits = max(max_logits, float((a - b).abs().max()))
        proof[name] = dict(count=len(condition), mismatched=mismatches, maximum_logit_delta=max_logits)
    return proof


@torch.no_grad()
def benchmark(restorers, teacher, iq):
    for model in restorers.values():
        for _ in range(WARMUP):
            teacher(model(iq))
    timing = {name: [] for name in METHODS}
    for index in range(TRIALS):
        for name in METHODS if index % 2 == 0 else METHODS[::-1]:
            torch.cuda.synchronize(iq.device)
            begin = time.perf_counter()
            teacher(restorers[name](iq))
            torch.cuda.synchronize(iq.device)
            timing[name].append(1000. * (time.perf_counter() - begin))
    return {name: dict(median_ms=float(np.median(values)), p95_ms=float(np.quantile(values, .95)))
            for name, values in timing.items()}


def worker(runtime, side):
    rt = read(runtime)
    if rt['run_id'] != RUN or os.environ.get('CUDA_VISIBLE_DEVICES') != str(GPUS[side]):
        raise ValueError('Expected the registered source end-to-end worker')
    started = time.monotonic()
    _, ids, _ = joint.window_screen.source_with_spawn_path(rt, side)
    base = formal.source.parent
    fit, _ = base.prior.stages.previous.partition(np.asarray(ids))
    clean, practical, clean_logits, practical_logits = base.cache.load_fit(rt, side, fit, torch.device('cuda'))
    project = Path(rt['project'])
    teacher = joint.source_teacher(rt, side)
    # Exercise the exact formally used adapter and selection, choosing only the executor.
    restorers = {name: formal.load_candidate(project, side, execution=name) for name in METHODS}
    with torch.no_grad():
        readable = teacher(torch.cat((clean[:BATCH[side]], practical[:BATCH[side]])))
        torch.testing.assert_close(readable, torch.cat((clean_logits[:BATCH[side]], practical_logits[:BATCH[side]])),
                                   rtol=1.e-5, atol=1.e-5)
        actual = restorers['graph'](practical[:2])
        expected = restorers['original'](practical[:2])
        torch.testing.assert_close(actual, expected, rtol=5.e-4, atol=2.e-4)
    print('UNIFIED_E2E_FORMAL_NATIVE_SOURCE_SMOKE', side, 'PASS', flush=True)
    evaluation = evaluate(restorers, teacher, clean[:COUNT], practical[:COUNT], BATCH[side])
    print('UNIFIED_E2E_PAIRED_READER', side, evaluation, flush=True)
    latencies = {str(batch): benchmark(restorers, teacher, practical[:batch]) for batch in (1, BATCH[side])}
    write(Path(rt['run_root']) / side / 'screen.json', dict(status='SOURCE_E2E_CHECKED', dataset=side,
          code_commit=rt['code_commit'], source_role='U_s', routine='formal_SelectedRestorer_with_original_reader',
          optimizer_steps=0, target_reads=0, source_tx_reads=0, source_v_reads=0, batch=BATCH[side],
          evaluation=evaluation, latencies=latencies, source_pairs=COUNT, warmup=WARMUP, trials=TRIALS,
          graph_setup=restorers['graph'].runtime.setup(), elapsed_seconds=time.monotonic()-started))


def dispatch(runtime):
    root = joint.window_screen.run_workers(runtime, run=RUN, module=MODULE, gpus=GPUS)
    rows = {side: read(root / side / 'screen.json') for side in GPUS}
    if any(row['status'] != 'SOURCE_E2E_CHECKED' or set(row['evaluation']) != {'clean', 'practical'}
           for row in rows.values()):
        raise ValueError('Missing source end-to-end prediction or timing')
    differences = {side: sum(r['mismatched'] for r in row['evaluation'].values()) for side, row in rows.items()}
    joint.training.write_atomic(root / 'state.json', dict(status='COMPLETE', target_reads=0,
        comparable=not any(differences.values()), mismatched=differences))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    for name in ('dispatch', 'worker'):
        command = commands.add_parser(name)
        command.add_argument('runtime', type=Path)
        if name == 'worker':
            command.add_argument('side', choices=tuple(GPUS))
    args = vars(parser.parse_args())
    {'dispatch': dispatch, 'worker': worker}[args.pop('action')](**args)
