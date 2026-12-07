"""Run both frozen R170 arms on the matched IQ-only formal matrix."""

import argparse
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
import time

import numpy as np
import torch

from experiments.cric_dura_comparison.evaluation import handle
from experiments.cric_dura_comparison.io import read, write
from . import observation_gain_clean_source as source
from . import shared_scratch_formal as prediction
from .dura_real_gain_fit import DEVICE, as_complex
from .observation_gain import load_observation_restorer
from .shared_practical_urban_run import source_teacher
from .w24_native_full import TARGET

MODULE = 'experiments.pamf_lora_main.observation_gain_r170_formal'
RUN = '20261207-phase1-r170-formal-lora-wisig-s2026120541-r174'
SOURCE = source.FIRST_MEASUREMENT_RUN
TRAIN_COMMIT = '0019005cda9611b682af29d77c58d492729c304f'
ARMS = ('first_measured_sample', 'first_measured_adjoint')
BATCH = {'lora': 8, 'wisig': 64}
PARTS = {
    **{f'lora-{i}': ('lora', gpu, tuple(TARGET[i::3])) for i, gpu in enumerate((7, 6, 2))},
    'wisig-0': ('wisig', 0, ('cross_rx',)),
    'wisig-1': ('wisig', 1, ('cross_both',)),
}
LORA_TARGET = 'releases/20261122-phase1-lora-full-aligned-data-r01-release/data/target'
WISIG_VIEWS = 'runs/20261123-phase1-wisig-r69-paired-main-m6-r01/full_views'
WISIG_CONFIG = ('runs/20261027-phase1-pamf-repl-shuffled-views-m16-r02/configs/'
                'predict__main_split-repl-shuffled_time-3view-s2026092701.json')
EXPOSURE = 'local_artifacts/shared_exposed_complementarity_20261129/formal_exposure.json'


def source_weights(project, dataset):
    runtime = project / 'releases' / f'{SOURCE}-release' / 'runtime.json'
    rt, _, root, cfg = source.spec(runtime)
    state = read(root / 'state.json')
    if (rt['run_id'] != SOURCE or rt['code_commit'] != TRAIN_COMMIT or
            state.get('status') != 'SOURCE_SCORED' or state.get('truth_last') is not True or
            state.get('target_reads') != 0):
        raise ValueError('Expected the completed, target-blind R170 source run')
    source.verify_weights(root, dataset, rt, cfg)
    return {arm: load_observation_restorer(root / dataset / arm / 'model.pt', DEVICE)
            for arm in ARMS}


def incoming(project, root, dataset, member):
    if dataset == 'lora':
        from .full_packet_views import native, target_contract

        target = project / LORA_TARGET
        target_contract(target)
        for view in prediction.formal.VIEWS:
            if view == 'clean':
                iq = native(target, member, prediction.formal.LORA_N)
            else:
                from .lora_practical_cache import load_view

                cache = root / 'lora-iq'
                path = cache / member / (view + '.npy')
                while not path.is_file():
                    time.sleep(2)
                iq = load_view(cache, member, view)
            yield view, iq, None
    else:
        cfg = read(project / WISIG_CONFIG)
        manifest, ids, pos = handle(project / WISIG_VIEWS / member, cfg['classes'])
        count = prediction.formal.SPLITS[member]
        if manifest['channel'] != 'full/post_sync/noeq' or len(ids) != count:
            raise ValueError('Wrong registered WiSig observation contract')
        yield 'ids', ids, None
        for view in prediction.formal.VIEWS:
            path = (Path(manifest['clean_ref']) if view == 'clean' else
                    Path(manifest['observations_root']) / (view + '.npy'))
            iq = np.load(path, mmap_mode='r', allow_pickle=False)
            if iq.shape[1:] != (2, 256) or iq.dtype != np.float32:
                raise ValueError('Wrong native WiSig IQ shape or dtype')
            yield view, iq, pos


@torch.no_grad()
def worker(runtime, part):
    rt = read(runtime)
    dataset, gpu, members = PARTS[part]
    if rt['run_id'] != RUN or os.environ.get('CUDA_VISIBLE_DEVICES') != str(gpu):
        raise ValueError('Expected the registered formal worker')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    project, root = Path(rt['project']), Path(rt['run_root'])
    models = source_weights(project, dataset)
    raw, ids = prediction.source_run.source_data(rt, dataset)
    teacher = source_teacher(rt, dataset, differentiable=False)
    batch_size = BATCH[dataset]
    expected_length = 8192 if dataset == 'lora' else 256
    classes = 10 if dataset == 'lora' else 6

    def decide(model, signal):
        restored = model(signal)
        logits = teacher(restored)
        if restored.shape != signal.shape or logits.shape != (len(signal), classes):
            raise ValueError('Unexpected native recovery or frozen default head output')
        return np.asarray(logits.argmax(1).tolist(), dtype=np.int16)

    sample = as_complex(raw[np.asarray(ids[:batch_size])])
    if sample.shape != (batch_size, expected_length):
        raise ValueError('Wrong registered native source-IQ smoke signature')
    for arm, model in models.items():
        decisions = decide(model, sample)
        if not np.array_equal(decisions, np.concatenate([decide(model, item) for item in sample.split(4 if dataset == 'lora' else 32)])):
            raise ValueError(f'Source decisions depend on batching for {dataset}/{arm}')
    write(root / f'{part}.smoke.json', dict(status='PASS', dataset=dataset, arms=list(models)))
    print('R170_NO_QUERY_SMOKE', part, 'PASS', flush=True)
    # Both same-side checkpoints see the exact same received IQ in the same batch.
    for member in members:
        folders = {arm: root / arm / 'candidate' / dataset / member for arm in models}
        for folder in folders.values():
            folder.mkdir(parents=True)
        count = prediction.formal.LORA_N if dataset == 'lora' else prediction.formal.SPLITS[member]
        for view, iq, pos in incoming(project, root, dataset, member):
            if view == 'ids':
                for folder in folders.values():
                    prediction.formal.save_array(folder / 'ids.npy', iq)
                continue
            result = {arm: np.empty(count, dtype=np.int16) for arm in models}
            for start in range(0, count, batch_size):
                end = min(start + batch_size, count)
                indexes = slice(start, end) if pos is None else pos[start:end]
                signal = as_complex(np.array(iq[indexes], copy=True))
                for arm, model in models.items():
                    result[arm][start:end] = decide(model, signal)
            for arm, folder in folders.items():
                prediction.formal.save_array(folder / (view + '.npy'), result[arm])
            print('R170_FORMAL_PREDICTED', part, member, view, count, flush=True)


def assemble(root, project):
    old = prediction.source_run.RUN
    try:
        for arm in ARMS:
            prediction.source_run.RUN = f'{SOURCE}/{arm}'
            for dataset in BATCH:
                write(root / arm / 'candidate' / dataset / 'complete.json',
                      dict(status='CANDIDATE_PREDICTIONS_FROZEN', candidate=prediction.source_run.RUN,
                           dataset=dataset, truth_read=False))
            prediction.assemble(root / arm, project)
    finally:
        prediction.source_run.RUN = old
    state = dict(status='ALL_FORMAL_PREDICTIONS_FROZEN', target_truth_read=False,
                 arms=list(ARMS), views=list(prediction.formal.VIEWS))
    for arm in ARMS:
        write(root / arm / 'state.json', state)
    source.atomic(root / 'state.json', state)


def require_all_frozen(root):
    state = read(root / 'state.json')
    if (state.get('status') != 'ALL_FORMAL_PREDICTIONS_FROZEN' or
            state.get('target_truth_read') is not False or state.get('arms') != list(ARMS)):
        raise ValueError('Both arms and both datasets must be frozen before truth access')


def score_wisig(runtime):
    from . import shared_jointfailure_formal_score as scoring

    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('Scoring must run in a separate CPU process')
    rt = read(runtime)
    root, project = Path(rt['run_root']), Path(rt['project'])
    require_all_frozen(root)
    for arm in ARMS:
        scoring.formal.PARENT = f'{SOURCE}/{arm}'
        scoring.score_wisig(root / arm, project, project / EXPOSURE, root / 'independent-score' / arm)


def dispatch(runtime):
    rt = read(runtime)
    root, project = Path(rt['run_root']), Path(rt['project'])
    if rt['run_id'] != RUN or root != project / 'runs' / RUN:
        raise ValueError('Expected the immutable R170 formal output root')
    root.mkdir(exist_ok=False)
    waiting, active, done = set(PARTS), {}, set()
    renderer = None

    def launch(name, command, gpu=''):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, OMP_NUM_THREADS='2',
                   OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='2')
        with (root / f'{name}.log').open('x', encoding='utf-8') as log:
            return subprocess.Popen([sys.executable, '-u', '-m', *command], env=env, stdin=subprocess.DEVNULL,
                                    stdout=log, stderr=subprocess.STDOUT)

    def state(status, **fields):
        source.atomic(root / 'state.json',
            dict(status=status, target_truth_read=False, waiting=sorted(waiting), done=sorted(done),
                 workers={part: job.pid for part, job in active.items()}, **fields))

    try:
        while waiting or active:
            for part, job in list(active.items()):
                code = job.poll()
                if code is not None:
                    if code:
                        raise RuntimeError(f'Shard {part} failed with code {code}')
                    del active[part]
                    done.add(part)
            available = source.shared.free_memory() if waiting else {}
            for part in sorted(waiting):
                dataset, gpu, _ = PARTS[part]
                if available.get(gpu, 0) >= (6144 if dataset == 'lora' else 4096):
                    active[part] = launch(part, (MODULE, 'worker', str(runtime), part), str(gpu))
                    waiting.remove(part)
            if renderer is None and any((root / f'{part}.smoke.json').is_file() for part in PARTS
                                        if PARTS[part][0] == 'lora'):
                simulator = Path(rt['frozen_sources']['G']) / 'code'
                renderer = launch('lora-iq', ('experiments.pamf_lora_main.lora_practical_cache',
                    '--target', str(project / LORA_TARGET), '--simulator', str(simulator),
                    '--output', str(root / 'lora-iq'), '--workers', '8'))
            if renderer is not None and renderer.poll() not in (None, 0):
                raise RuntimeError(f'LoRa received-IQ producer failed with code {renderer.returncode}')
            state('PREDICTING' if active else 'WAIT_GPU', renderer=renderer.pid if renderer else None)
            if waiting or active:
                time.sleep(5)
        if renderer is None or renderer.wait() != 0:
            raise RuntimeError('LoRa received-IQ producer did not complete')
        from .lora_practical_cache import check

        check(root / 'lora-iq', project / LORA_TARGET, Path(rt['frozen_sources']['G']) / 'code')
        assemble(root, project)
    except Exception as error:
        state('FAILED', error=str(error))
        for job in (*active.values(), renderer):
            if job is not None and job.poll() is None:
                job.terminate()
        raise
    scorer = launch('wisig-score', (MODULE, 'score-wisig', str(runtime)))
    if scorer.wait():
        raise RuntimeError('WiSig independent scoring failed; frozen predictions are retained')


def watch_local(ssh_config, prediction_remote, local_root, dataset, exposure_file):
    import json

    from . import shared_jointfailure_formal_score as scoring
    from .shared_jointfailure_score_dispatch import watch_local as score_lora

    if PurePosixPath(prediction_remote).name != RUN or os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('Expected the R170 formal matrix and a separate CPU truth-side process')
    connection = ['-F', str(ssh_config), '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10']
    flags = subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0
    failures = 0
    while True:
        try:
            result = subprocess.run(['ssh', *connection, 'N607', 'cat', prediction_remote + '/state.json'],
                                    capture_output=True, text=True, check=True, timeout=30, creationflags=flags)
            state = json.loads(result.stdout)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
            failures += 1
            if failures >= 5:
                raise
            print(f'R170_FORMAL_STATE_RETRY {failures}: {error}', flush=True)
        else:
            failures = 0
            if state.get('status') == 'FAILED':
                raise RuntimeError('R170 formal prediction failed; truth remains closed')
            if (state.get('status') == 'ALL_FORMAL_PREDICTIONS_FROZEN' and
                    state.get('target_truth_read') is False and state.get('arms') == list(ARMS)):
                break
        time.sleep(30)
    for arm in ARMS:
        scoring.formal.PARENT = f'{SOURCE}/{arm}'
        score_lora(ssh_config, f'{prediction_remote}/{arm}', local_root / arm, dataset, exposure_file)


def publish(repo, output, context, ssh_config):
    from .publish import release, release_commit

    data = read(context)
    rt = {key: data[key] for key in ('project', 'python', 'frozen_sources')}
    project = PurePosixPath(rt['project'])
    root = project / 'runs' / RUN
    dependencies = (f'releases/{SOURCE}-release', f'runs/{SOURCE}', f'runs/{prediction.BASELINE}',
                    LORA_TARGET, WISIG_VIEWS, WISIG_CONFIG, EXPOSURE)
    rt.update(run_id=RUN, runner=MODULE, code_commit=release_commit(repo), run_root=str(root),
              release_root=str(project / 'releases' / f'{RUN}-release'),
              external_releases=[str(project / item) for item in dependencies])
    release(repo, output, rt, ssh_config, archive_extras=('tools/r17_activation_factorization.py',))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    for name in ('dispatch', 'worker', 'score-wisig'):
        command = actions.add_parser(name)
        command.add_argument('runtime', type=Path)
        if name == 'worker':
            command.add_argument('part', choices=PARTS)
    local = actions.add_parser('watch-local')
    for field in ('ssh-config', 'local-root', 'dataset', 'exposure-file'):
        local.add_argument('--' + field, type=Path, required=True)
    local.add_argument('--prediction-remote', required=True)
    pub = actions.add_parser('publish')
    for field in ('repo', 'output', 'context', 'ssh-config'):
        pub.add_argument('--' + field, type=Path, required=True)
    args = vars(parser.parse_args())
    action = args.pop('action')
    {'dispatch': dispatch, 'worker': worker, 'score-wisig': score_wisig,
     'watch-local': watch_local, 'publish': publish}[action](**args)



if __name__ == '__main__':
    main()
