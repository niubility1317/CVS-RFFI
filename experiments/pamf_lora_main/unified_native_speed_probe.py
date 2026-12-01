"""Check original frozen routing predictions and time native execution."""

import argparse
import os
from pathlib import Path
import time

import numpy as np
import torch

from experiments.pamf_lora_main import unified_measurement_fusion as last
from experiments.pamf_lora_main.data import VIEWS
from experiments.pamf_lora_main.unified_native_engine import NativeRestorationEngine
from experiments.pamf_restoration.models import complex_iq, pair


RUN = '20261201-phase1-unified-native-speed-source-s2026120261-r01'
LORA_REPLAY = '20261201-phase1-unified-native-speed-source-s2026120261-r02'
FIRST_COMMIT = 'd7ae1f85bcc83d3b8187e3641d9c4e029c3857f4'
MODULE = 'experiments.pamf_lora_main.unified_native_speed_probe'
SEED, COUNT, WARMUP, TRIALS = 2026120262, 128, 6, 36
IQ_MAX_TOLERANCE = 5.e-4
GPUS, BATCH, joint = last.GPUS, last.BATCH, last.joint
read, write = last.read, last.write
MODES = ('original', 'reuse', 'graph')


@torch.no_grad()
def verify_views(functions, teacher, inputs, side):
    # The archived LoRa Sinc filter cache requires PyTorch version counters.
    result = {}
    for view in VIEWS:
        differences = {name: dict(max_iq=0., mismatched=0) for name in MODES[1:]}
        count = len(inputs[view])
        for raw in inputs[view].split(BATCH[side]):
            native = pair(raw) if side == 'wisig' else raw
            waves = [function(native) for function in functions.values()]
            if any(wave.shape != native.shape or wave.dtype != native.dtype for wave in waves):
                raise ValueError('Expected original native IQ shape and dtype')
            complex_waves = [complex_iq(wave) if side == 'wisig' else wave for wave in waves]
            scores = last.prior.relative.predictions(teacher, *complex_waves)
            for name, wave, prediction in zip(MODES[1:], complex_waves[1:], scores[:, 1:].unbind(1), strict=True):
                actual = float((complex_waves[0] - wave).abs().max())
                row = differences[name]
                row['max_iq'] = max(actual, row['max_iq'])
                row['mismatched'] += int((scores[:, 0] != prediction).sum())
        result[view] = dict(count=count, comparisons=differences)
        print('UNIFIED_SPEED_VIEW', side, view, count, differences, flush=True)
    return result


@torch.inference_mode()
def benchmark(functions, native):
    for function in functions.values():
        for _ in range(WARMUP):
            function(native)
    durations = {name: [] for name in functions}
    names = tuple(functions)
    for step in range(TRIALS):
        for method in names[step % len(names):] + names[:step % len(names)]:
            function = functions[method]
            torch.cuda.synchronize(native.device)
            begin = time.perf_counter()
            function(native)
            torch.cuda.synchronize(native.device)
            durations[method].append(1000. * (time.perf_counter() - begin))
    return {name: dict(median_ms=float(np.median(values)), p95_ms=float(np.quantile(values, .95)))
            for name, values in durations.items()}


def worker(runtime, side):
    rt = read(runtime)
    run = rt['run_id']
    if (run not in (RUN, LORA_REPLAY) or (run == LORA_REPLAY and side != 'lora')
            or os.environ.get('CUDA_VISIBLE_DEVICES') != str(GPUS[side])):
        raise ValueError('Expected the registered restored native speed worker')
    start = time.monotonic()
    source, ids, spawn_paths = joint.window_screen.source_with_spawn_path(rt, side)
    previous, parent, relative = last.prior.previous, last.prior.previous.parent, last.prior.relative
    base = previous.load_model(Path(rt['project']), side, torch.device('cuda'))
    teacher = joint.source_teacher(rt, side)
    eager = NativeRestorationEngine(base, graph=False)
    captured = NativeRestorationEngine(base, graph=True)
    def original(native):
        return base(native, routing='raw_protection')
    functions = {'original': original, 'reuse': eager, 'graph': captured}
    prior = last.prior
    known = (parent.prior.SEED+1, parent.SEED+1, previous.SEED, previous.SEVEN_SEED,
             relative.SEED+1, prior.SCREEN_SEED, last.corrector.SEED+1, last.SCREEN_SEED)
    fit, held = parent.prior.stages.previous.partition(np.asarray(ids), followup_seed=SEED, excluded_screens=known)
    cached = parent.cache.load_fit(rt, side, fit, 'cpu')
    sample = cached[1][:2].to('cuda')
    del cached
    with torch.inference_mode():
        native = pair(sample) if side == 'wisig' else sample
        reference = original(native)
        for function in (eager, captured):
            torch.testing.assert_close(function(native), reference, rtol=5.e-4, atol=2.e-4)
        # The second replay must preserve caller-owned output from the first.
        snapshot = captured(native)
        frozen = snapshot.clone()
        captured(native.roll(1, dims=-1))
        torch.testing.assert_close(snapshot, frozen, rtol=0, atol=0)
    print('UNIFIED_SPEED_NATIVE_CHECKPOINT_SMOKE', side, 'PASS', flush=True)
    held = held[:COUNT]
    packets = joint.source_io.packet_arrays(source, held, side)
    views = {'clean': joint.source_io.unit_iq(packets), **previous.seven_views(packets, held, side, spawn_paths)}
    ready = time.monotonic()
    results = verify_views(functions, teacher, views, side)
    timed = time.monotonic()
    inp = views['practical_low_urban'][:BATCH[side]]
    sample = pair(inp) if side == 'wisig' else inp
    latencies = {str(size): benchmark(functions, sample[:size]) for size in (1, BATCH[side])}
    folder = Path(rt['run_root']) / side
    proof = dict(status='SOURCE_SPEED_CHECKED', dataset=side, code_commit=rt['code_commit'], source_role='U_s',
        packets=len(held), source_tx_reads=0, source_v_reads=0, target_reads=0, optimizer_steps=0,
        batch=BATCH[side], warmup=WARMUP, trials=TRIALS, views=results, latency=latencies, graph_setup=captured.setup(),
        preparation_seconds=ready-start, verification_seconds=timed-ready, benchmark_seconds=time.monotonic()-timed,
        max_cuda_memory_bytes=torch.cuda.max_memory_allocated())
    write(folder / 'screen.json', proof)


def dispatch(runtime):
    rt = read(runtime)
    run = rt['run_id']
    if run not in (RUN, LORA_REPLAY):
        raise ValueError('Expected a registered native acceleration run')
    gpus = {'lora': GPUS['lora']} if run == LORA_REPLAY else GPUS
    results = {}
    if run == LORA_REPLAY:
        original = Path(rt['project']) / 'runs' / RUN
        row = read(original / 'wisig' / 'screen.json')
        expected = dict(status='SOURCE_SPEED_CHECKED', dataset='wisig', code_commit=FIRST_COMMIT,
                        source_role='U_s', packets=COUNT, source_tx_reads=0, source_v_reads=0,
                        target_reads=0, optimizer_steps=0, batch=BATCH['wisig'], warmup=WARMUP, trials=TRIALS)
        if any(row.get(name) != value for name, value in expected.items()) or set(row['views']) != set(VIEWS):
            raise ValueError('Expected the complete equivalent original WiSig acceleration proof')
        results['wisig'] = row
    root = joint.window_screen.run_workers(runtime, run=run, module=MODULE, gpus=gpus)
    results.update({side: read(root / side / 'screen.json') for side in gpus})
    if any(row['status'] != 'SOURCE_SPEED_CHECKED' or set(row['views']) != set(VIEWS) for row in results.values()):
        raise ValueError('Incomplete source speed and parity rows')
    parity = {side: {mode: sum(view['comparisons'][mode]['mismatched'] for view in row['views'].values())
                     for mode in MODES[1:]} for side, row in results.items()}
    precision = {side: {mode: max(view['comparisons'][mode]['max_iq'] for view in row['views'].values())
                        for mode in MODES[1:]} for side, row in results.items()}
    comparable = (all(change == 0 for metrics in parity.values() for change in metrics.values())
                  and all(error <= IQ_MAX_TOLERANCE for metrics in precision.values() for error in metrics.values()))
    joint.training.write_atomic(root / 'state.json', dict(status='COMPLETE', target_reads=0,
        comparable=comparable, mismatched=parity, max_iq=precision, iq_limit=IQ_MAX_TOLERANCE,
        reused_wisig=RUN if run == LORA_REPLAY else None))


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
