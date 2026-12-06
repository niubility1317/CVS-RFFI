"""Run frozen R65 spectral28 on the explicitly authorized two-dataset formal matrix."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from functools import partial
import multiprocessing
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
import time

import numpy as np
import torch

from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main import shared_scratch_formal as prediction
from experiments.pamf_lora_main import shared_jointfailure_formal_score as scoring
from experiments.pamf_lora_main import unified_best_formal_train as training
from experiments.pamf_lora_main import observation_gain_clean_source as source_protocol
from experiments.pamf_lora_main.observation_gain import load_observation_restorer
from experiments.pamf_lora_main.w24_native_full import TARGET


MODULE = 'experiments.pamf_lora_main.observation_gain_formal'
RUN = '20261206-phase1-r65-spectral28-formal-lora-wisig-s2026120541-r71'
SOURCE = '20261206-phase1-spectral-capacity-lora-wisig-s2026120541-r65'
SCORE_RUN = '20261206-phase1-r65-spectral28-score-lora-wisig-s2026120541-r71'
TRAIN_COMMIT = '3f97a35a310cc5ed00063de67c48cd0e57ac804b'
BATCH = {'lora': 8, 'wisig': 64}
PARTS = {
    **{f'lora-{i}': ('lora', gpu, tuple(TARGET[i::2])) for i, gpu in enumerate((6, 3))},
    'wisig-0': ('wisig', 0, ('cross_rx',)),
    'wisig-1': ('wisig', 1, ('cross_both',)),
}
LATENCY_PARTS = ('lora-0', 'wisig-0')


@contextmanager
def prediction_identity():
    old = prediction.RUN, prediction.source_run.RUN, prediction.load_candidate
    prediction.RUN, prediction.source_run.RUN = RUN, SOURCE
    prediction.load_candidate = load_candidate
    try:
        yield
    finally:
        prediction.RUN, prediction.source_run.RUN, prediction.load_candidate = old


def load_candidate(project, dataset):
    source_root = project / 'runs' / SOURCE
    state = read(source_root / 'state.json')
    if state.get('status') != 'SOURCE_SCORED' or not state.get('truth_last') or state.get('target_reads') != 0:
        raise ValueError('Expected R65 frozen source-only weights')
    runtime = project / 'releases' / f'{SOURCE}-release' / 'runtime.json'
    parent_rt, _, verified_root, cfg = source_protocol.spec(runtime)
    if verified_root != source_root or parent_rt['code_commit'] != TRAIN_COMMIT:
        raise ValueError('R65 training identity differs')
    source_protocol.verify_weights(source_root, dataset, parent_rt, cfg)
    proof = read(source_root / dataset / 'spectral28' / 'fit.json')
    if proof['code_commit'] != TRAIN_COMMIT or proof['spectral_width'] != 28:
        raise ValueError('Expected the exact same-side spectral28 checkpoint')
    return load_observation_restorer(source_root / dataset / 'spectral28' / 'model.pt', prediction.DEVICE)


@torch.no_grad()
def latency(path, iq, model, teacher):
    def measure(task):
        for _ in range(16):
            task()
        torch.cuda.synchronize()
        seconds = []
        for _ in range(50):
            start = time.perf_counter()
            task()
            torch.cuda.synchronize()
            seconds.append((time.perf_counter()-start)*1.e3)
        return dict(p50_ms=float(np.median(seconds)), p95_ms=float(np.percentile(seconds, 95)))

    g = measure(lambda: model(iq))
    f = measure(lambda: teacher(iq))
    g_f = measure(lambda: teacher(model(iq)))
    write(path, dict(batch=1, iterations=50, warmup=16, input='source_U', tf32=False,
                     restoration=g, recognition=f, restored_recognition=g_f))


@contextmanager
def lora_renderer(rt):
    with ProcessPoolExecutor(max_workers=rt['cpu_workers'], mp_context=multiprocessing.get_context('spawn')) as pool:
        def render(view, receiver, packets):
            from experiments.pamf_lora_main.lora_native_channel import channel_job

            original = sys.path.copy()
            simulator = str(Path(rt['frozen_sources']['G']) / 'code')
            try:
                sys.path[:] = [rt['release_root'], simulator, *original]
                rows = pool.map(partial(channel_job, view, receiver), enumerate(packets), chunksize=16)
                return np.stack(list(rows))
            finally:
                sys.path[:] = original

        yield render


def worker(runtime, part):
    rt = read(runtime)
    dataset, gpu, members = PARTS[part]
    if rt['run_id'] != RUN or os.environ.get('CUDA_VISIBLE_DEVICES') != str(gpu):
        raise ValueError('Expected the registered formal prediction worker')
    root = Path(rt['run_root'])
    profile = partial(latency, root / f'{dataset}-latency.json') if part in LATENCY_PARTS else None
    kwargs = dict(part=(part, members), batch_size=BATCH[dataset], profile=profile)
    with prediction_identity():
        if dataset == 'lora':
            with lora_renderer(rt) as render:
                prediction.worker(runtime, dataset, render_lora=render, **kwargs)
        else:
            prediction.worker(runtime, dataset, **kwargs)


def assemble(root, project):
    for name, (dataset, _, members) in PARTS.items():
        folder = root / 'candidate' / dataset
        expected = dict(status='CANDIDATE_PREDICTIONS_FROZEN', candidate=SOURCE, dataset=dataset,
                        truth_read=False, members=list(members))
        if read(folder / f'{name}.json') != expected:
            raise ValueError('Formal prediction shard evidence differs from the registered scope')
    for dataset in BATCH:
        write(root / 'candidate' / dataset / 'complete.json',
              dict(status='CANDIDATE_PREDICTIONS_FROZEN', candidate=SOURCE, dataset=dataset, truth_read=False))
    with prediction_identity():
        prediction.assemble(root, project)


def score_wisig(runtime):
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('Independent scoring uses a CPU process')
    rt = read(runtime)
    project = Path(rt['project'])
    old = scoring.formal.PARENT
    try:
        scoring.formal.PARENT = SOURCE
        scoring.score_wisig(Path(rt['run_root']), project, Path(rt['exposure_file']),
                            project / 'runs' / SCORE_RUN / 'wisig')
    finally:
        scoring.formal.PARENT = old


def independent_score(runtime, rt):
    score = Path(rt['project']) / 'runs' / SCORE_RUN
    score.mkdir(exist_ok=False)
    state = score / 'state.json'
    write(state, dict(status='WISIG_INDEPENDENT_SCORING', truth_read=False))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1')
    try:
        with (score / 'wisig-score.log').open('x', encoding='utf-8') as log:
            subprocess.run([sys.executable, '-u', '-m', MODULE, 'score-wisig', str(runtime)],
                           env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, check=True)
        results = read(score / 'wisig' / 'scores.json')
        if results.get('status') != 'ANALYZED' or results.get('truth_last') is not True:
            raise ValueError('Missing verified independent WiSig score')
        write(state, dict(status='WISIG_SCORED_LORA_LOCAL_PENDING', truth_last=True), exclusive=False)
    except Exception as error:
        write(state, dict(status='FAILED', error=str(error)), exclusive=False)
        raise


def dispatch(runtime):
    rt = read(runtime)
    root, project = Path(rt['run_root']), Path(rt['project'])
    if rt['run_id'] != RUN or root != project / 'runs' / RUN:
        raise ValueError('Expected one immutable formal prediction root')
    train_root = project / 'runs' / SOURCE
    root.mkdir(exist_ok=False)
    waiting, active, done = set(PARTS), {}, set()

    def state(status, **fields):
        training.joint.training.write_atomic(root / 'state.json',
            dict(status=status, method='r65_spectral28', target_truth_read=False, waiting=sorted(waiting),
                 done=sorted(done), workers={part: job.pid for part, job in active.items()}, **fields))

    try:
        state('WAIT_SOURCE_OR_GPU')
        while waiting or active:
            for part, process in list(active.items()):
                code = process.poll()
                if code is not None:
                    if code:
                        raise RuntimeError(f'Formal shard {part} failed with code {code}')
                    del active[part]
                    done.add(part)
            available = source_protocol.shared.free_memory() if waiting else {}
            source_state = read(train_root / 'state.json') if (train_root / 'state.json').is_file() else {}
            if source_state.get('status') == 'TECHNICAL_FAILURE':
                raise RuntimeError('Formal source training failed')
            for part in sorted(waiting):
                dataset, gpu, _ = PARTS[part]
                if (available.get(gpu, 0) < (6144 if dataset == 'lora' else 4096) or
                        not (train_root / dataset / 'spectral28' / 'fit.json').is_file()):
                    continue
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='2',
                           OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='2')
                with (root / f'{part}.log').open('x', encoding='utf-8') as log:
                    command = [sys.executable, '-u', '-m', MODULE, 'worker', str(runtime), part]
                    active[part] = subprocess.Popen(command, env=env, stdin=subprocess.DEVNULL,
                                                    stdout=log, stderr=subprocess.STDOUT)
                waiting.remove(part)
            state('CANDIDATE_PREDICTING' if active else 'WAIT_SOURCE_OR_GPU')
            if waiting or active:
                time.sleep(10)
        assemble(root, project)
        state('ALL_FORMAL_PREDICTIONS_FROZEN', datasets=list(BATCH), views=list(prediction.formal.VIEWS),
              controls_from=prediction.BASELINE, candidate=SOURCE)
    except Exception as error:
        state('FAILED', error=str(error))
        raise
    independent_score(runtime, rt)


def watch_local(ssh_config, prediction_remote, local_root, dataset, exposure_file):
    from experiments.pamf_lora_main.shared_jointfailure_score_dispatch import watch_local as original

    if PurePosixPath(prediction_remote).name != RUN:
        raise ValueError('Expected the registered remote formal matrix')
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    old = scoring.formal.PARENT
    try:
        scoring.formal.PARENT = SOURCE
        original(ssh_config, prediction_remote, local_root, dataset, exposure_file)
    finally:
        scoring.formal.PARENT = old


def publish(repo, output, context, ssh_config):
    from experiments.pamf_lora_main.publish import release, release_commit

    data = read(context)
    rt = {key: data[key] for key in ('project', 'python', 'frozen_sources')}
    project = PurePosixPath(rt['project'])
    runs, releases = project / 'runs', project / 'releases'
    exposure = project / 'local_artifacts' / 'shared_exposed_complementarity_20261129' / 'formal_exposure.json'
    dependencies = (
        releases / (SOURCE + '-release'), runs / prediction.BASELINE,
        releases / '20261122-phase1-lora-full-aligned-data-r01-release' / 'data' / 'target',
        runs / '20261123-phase1-wisig-r69-paired-main-m6-r01', exposure,
    )
    rt.update(run_id=RUN, runner=MODULE, code_commit=release_commit(repo),
              run_root=str(runs / RUN), release_root=str(releases / (RUN + '-release')),
              cpu_workers=2, exposure_file=str(exposure), external_releases=list(map(str, dependencies)))
    release(repo, output, rt, ssh_config, archive_extras=('tools/r17_activation_factorization.py',))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    for name in ('dispatch', 'worker', 'score-wisig'):
        command = actions.add_parser(name)
        command.add_argument('runtime', type=Path)
        if name == 'worker':
            command.add_argument('part', choices=tuple(PARTS))
    pub = actions.add_parser('publish')
    for name in ('repo', 'output', 'context', 'ssh-config'):
        pub.add_argument('--' + name, type=Path, required=True)
    local = actions.add_parser('watch-local')
    for name in ('ssh-config', 'local-root', 'dataset', 'exposure-file'):
        local.add_argument('--' + name, type=Path, required=True)
    local.add_argument('--prediction-remote', required=True)
    args = vars(parser.parse_args())
    action = args.pop('action')
    {'dispatch': dispatch, 'worker': worker, 'publish': publish, 'score-wisig': score_wisig,
     'watch-local': watch_local}[action](**args)
