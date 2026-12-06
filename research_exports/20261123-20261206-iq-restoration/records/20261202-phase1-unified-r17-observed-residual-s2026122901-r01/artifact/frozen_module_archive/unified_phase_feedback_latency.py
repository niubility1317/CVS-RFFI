"""Measure the two frozen unified restorers using source-U packets only."""

import argparse
import inspect
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
import time

import numpy as np
import torch

from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main import unified_phase_feedback_train as training
from experiments.pamf_lora_main.dura_real_gain_fit import as_complex
from experiments.pamf_lora_main.shared_jointfailure_latency import component_parameters
from experiments.pamf_lora_main.shared_practical_urban_run import source_teacher


MODULE = 'experiments.pamf_lora_main.unified_phase_feedback_latency'
RUN = f'20261130-phase1-unified-phase-b1-s{training.SEED}-{training.REVISION}'
WIDTH = {'lora': 8192, 'wisig': 256}
WARMUP = 10
SAMPLES = 100
BOUNDARIES = {
    'G': 'Host IQ conversion and CUDA transfer through synchronized restored CUDA IQ',
    'G+F': 'Same host IQ input through CPU-visible frozen default-head class index, including LoRa aperture',
}


def check_runtime(rt):
    if rt['run_id'] != RUN or rt['training_code_commit'] != rt['code_commit']:
        raise ValueError('Expected the benchmark and training to use the same registered release commit')
    if type(rt['gpu']) is not int or not 0 <= rt['gpu'] < 8:
        raise ValueError('Expected one preregistered N607 physical GPU 0–7')


def measure(operations):
    """Warm up each path and rotate measured order on the same selected packet."""
    keys = tuple(operations)
    times = {key: [] for key in keys}
    for _ in range(WARMUP):
        for operation in operations.values():
            operation()
    torch.cuda.synchronize()

    for repeat in range(SAMPLES):
        for offset in range(len(keys)):
            key = keys[(repeat + offset) % len(keys)]
            start = time.perf_counter()
            operations[key]()
            torch.cuda.synchronize()
            times[key].append(1000 * (time.perf_counter() - start))

    return {key: dict(ms_median=float(np.median(values)),
                      ms_p95=float(np.percentile(values, 95))) for key, values in times.items()}


@torch.no_grad()
def worker(runtime, dataset):
    rt = read(runtime)
    check_runtime(rt)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != str(rt['gpu']):
        raise ValueError('Unexpected benchmark worker GPU placement')
    source, ids = training.source.source_data(rt, dataset)
    project = Path(rt['project'])
    models = {
        variant: training.load_frozen_model(project, dataset, variant, rt['training_code_commit'])
        for variant in training.VARIANTS
    }
    reader_path = source_teacher(rt, dataset)
    reader = inspect.getclosurevars(reader_path).nonlocals['reader']
    raw = source[np.asarray(ids[:2])]
    sample = np.ascontiguousarray(raw[:1])
    if as_complex(raw).shape != (2, WIDTH[dataset]):
        raise ValueError('Latency inputs must retain the registered native packet representation')

    def classify(restored):
        return reader_path(restored).argmax(1).cpu()

    for variant, model in models.items():
        expected = classify(model(as_complex(raw)))
        actual = torch.cat([classify(model(as_complex(raw[i:i + 1]))) for i in range(2)])
        if expected.shape != (2,) or not torch.equal(expected, actual):
            raise ValueError(f'{variant} B1 source predictions disagree with the two-packet path')
    print('UNIFIED_PHASE_B1_SOURCE_SMOKE', dataset, 'PASS', flush=True)

    operations = {}
    for variant, model in models.items():
        operations[variant, 'G'] = lambda network=model: network(as_complex(sample))
        operations[variant, 'G+F'] = lambda network=model: classify(network(as_complex(sample)))
    timings = measure(operations)

    values = dict(
        status='COMPLETE', dataset=dataset, iq_points=WIDTH[dataset], batch=1, samples=SAMPLES,
        warmup=WARMUP, gpu=torch.cuda.get_device_name(), physical_gpu=rt['gpu'],
        source_only=True, target_reads=0, truth_read=False, training_code_commit=rt['training_code_commit'],
        benchmark_code_commit=rt['code_commit'], sample_choice='First legal source-U packet',
        timing_order='Rotate both arms and both paths on the same packet each repeat',
        clock='perf_counter with CUDA synchronization after every measured path',
        numeric_policy='FP32, TF32 off', gpu_allocation='Shared host, no exclusivity asserted',
        checkpoint_load_included=False, source_file_io_included=False,
        signal_generation_included=False, boundaries=BOUNDARIES,
        variants={
            variant: dict(candidate=training.run_id(variant, 'train'),
                          recovery=component_parameters((model,)),
                          classifier=component_parameters((reader,)),
                          recovery_and_classifier=component_parameters((model, reader)),
                          paths={mode: timings[variant, mode] for mode in BOUNDARIES})
            for variant, model in models.items()
        },
    )
    write(Path(rt['run_root']) / (dataset + '.json'), values)
    print('UNIFIED_PHASE_B1_COMPLETE', dataset, values, flush=True)


def dispatch(runtime):
    rt = read(runtime)
    check_runtime(rt)
    root, project = Path(rt['run_root']), Path(rt['project'])
    root.mkdir(exist_ok=False)
    train_roots = [project / 'runs' / training.run_id(variant, 'train') for variant in training.VARIANTS]
    measured = []

    def set_state(status, **fields):
        training.write_atomic(root / 'state.json', dict(status=status, measured=list(measured),
            gpu=rt['gpu'], target_reads=0, truth_read=False, **fields))

    try:
        while True:
            states = [read(path / 'state.json') if (path / 'state.json').is_file() else {}
                      for path in train_roots]
            if any(state.get('status') == 'FAILED' for state in states):
                raise RuntimeError('At least one paired source arm failed before full freeze')
            if all(state.get('status') == 'SOURCE_FROZEN' for state in states):
                break
            set_state('WAIT_SOURCE_FROZEN')
            time.sleep(30)

        for dataset in WIDTH:
            while rt['gpu'] not in training.eligible_gpus():
                set_state('WAIT_REGISTERED_GPU', dataset=dataset)
                time.sleep(30)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(rt['gpu']), OMP_NUM_THREADS='2',
                       OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='2')
            with (root / (dataset + '.log')).open('x', encoding='utf-8') as log:
                job = subprocess.Popen(
                    [sys.executable, '-u', '-m', MODULE, 'worker', str(runtime), dataset],
                    env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
                set_state('MEASURING', dataset=dataset, worker=job.pid)
                if job.wait():
                    raise RuntimeError(f'{dataset} source-only B1 worker failed')
            result = read(root / (dataset + '.json'))
            if (result['status'], result['dataset'], set(result['variants'])) != (
                    'COMPLETE', dataset, set(training.VARIANTS)):
                raise ValueError(f'Incomplete {dataset} paired latency results')
            measured.append(dataset)
        set_state('COMPLETE')
    except Exception as error:
        set_state('FAILED', error=str(error))
        raise


def publish(repo, output, context, ssh_config, gpu):
    from experiments.pamf_lora_main.publish import release, release_commit

    ctx = read(context)
    rt = {key: ctx[key] for key in ('project', 'python', 'frozen_sources')}
    project = PurePosixPath(rt['project'])
    releases = project / 'releases'
    commit = release_commit(repo)
    rt.update(run_id=RUN, runner=MODULE, code_commit=commit, gpu=gpu,
              training_code_commit=commit, release_root=str(releases / (RUN + '-release')),
              run_root=str(project / 'runs' / RUN),
              external_releases=[str(releases / (training.run_id(variant, 'train') + '-release'))
                                 for variant in training.VARIANTS])
    check_runtime(rt)
    release(repo, output, rt, ssh_config, archive_extras=('tools/r17_activation_factorization.py',))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    for name in ('dispatch', 'worker'):
        command = actions.add_parser(name)
        command.add_argument('runtime', type=Path)
        if name == 'worker':
            command.add_argument('dataset', choices=tuple(WIDTH))
    pub = actions.add_parser('publish')
    for field in ('repo', 'output', 'context', 'ssh-config'):
        pub.add_argument('--' + field, required=True, type=Path)
    pub.add_argument('--gpu', required=True, type=int)
    args = vars(parser.parse_args())
    action = args.pop('action')
    {'dispatch': dispatch, 'worker': worker, 'publish': publish}[action](**args)


if __name__ == '__main__':
    main()
