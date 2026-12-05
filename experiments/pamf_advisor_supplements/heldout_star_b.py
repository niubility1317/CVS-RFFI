"""Three-seed STAR B, PAMF and PAMF+DURA on the previously exposed RX."""
import argparse
import os
from pathlib import Path
import statistics
import subprocess
import time

import numpy as np

from . import full_cohort as base
from . import independent_receiver as held

RUN = '20261205-phase1-heldrx24-12-star-b-m3-r01'
MODULE = 'experiments.pamf_advisor_supplements.heldout_star_b'
SEEDS = (2026092701, 2026092702, 2026092703)
ROUTES = ('PAMF', 'STAR_B', 'PAMF_DURA')
B_PILOT = '20261127-phase1-star-cross-rx-practical-s2026092701-m2-r01'
B_MATRIX = '20261127-phase1-star-b-practical-m57-r01'


def star_identity(project, seed):
    if seed == SEEDS[0]:
        run, row = B_PILOT, f'cross-rx-label-anchor-s{seed}'
    elif seed in SEEDS:
        run, row = B_MATRIX, f'F0-star-b-s{seed}'
    else:
        raise ValueError('Unregistered model seed')
    return run, row, str(Path(project) / 'runs' / run / 'F' / row / 'source')


def check_star_b(config, seed):
    recipe = config.get('recipe', {})
    if (config.get('model_seed') != seed or config.get('variant') != 'cross-rx-label-anchor'
            or config.get('checkpoint_init') != 'scratch'
            or recipe.get('cross_rx_identity_weight') != .20 or recipe.get('labeled_ce_floor') != .30):
        raise ValueError('Frozen checkpoint must be the registered STAR B recipe and seed')


def check_prediction_config(config):
    held.reject_predictor_truth(config)
    if config.get('model_seed') not in SEEDS:
        raise ValueError('Unregistered prediction seed')


def models(config):
    check_prediction_config(config)
    seed = config['model_seed']
    star_run, star_row, folder = star_identity(config['project'], seed)
    if config['star_source'] != folder:
        raise ValueError('STAR B source folder identity differs')
    check_star_b(base._read(Path(folder) / 'resolved_config.json'), seed)
    held.SEED, held.STAR_RUN, held.STAR_ROW = seed, star_run, star_row
    return held.models(config)


def smoke(config):
    import torch
    from experiments.cric_dura_comparison.io import tensor
    from experiments.pamf_stage2_inference.engine import InferenceEngine
    reader, g, star = models(config)
    x = tensor(np.asarray(np.load(config['source_smoke'], mmap_mode='r', allow_pickle=False)[:4], dtype=np.float32), 'cuda:0')
    with torch.inference_mode():
        restored = InferenceEngine(g, reuse=True, graph=True, native=False)(x)[0]
        base.logits(reader, x); base.logits(reader, restored)
        held.star_logits(star, x, 'clean'); held.star_logits(star, x, 'practical_high')
    base._write(config['smoke_output'], dict(status='PASS', model_seed=config['model_seed'],
        source_count=len(x), target_reads=0, models=['PAMF', 'STAR_B', 'DURA']))
    print('STAR_B_REAL_CHECKPOINT_NO_QUERY_SMOKE_PASS', config['model_seed'], flush=True)


def predict(config):
    import torch
    from experiments.cric_dura_comparison.io import tensor
    from experiments.pamf_channel_pl.restored_source import snapshot, unchanged
    from experiments.pamf_stage2_inference.engine import InferenceEngine
    from . import dura
    check_prediction_config(config)
    public = Path(config['public_data'])
    manifest = base._read(public / 'manifest.json')
    if (manifest['schema'], manifest['data_status'], manifest['receiver'], manifest['count']) != (
            'phase1_heldout_rx_v1', 'VALIDATED_ONCE', held.RECEIVER, held.TOTAL):
        raise ValueError('Held-out data contract differs')
    ids = np.load(public / 'ids.npy', allow_pickle=False)
    clean = np.load(public / 'iq.npy', mmap_mode='r', allow_pickle=False)
    if ids.shape != (held.TOTAL,) or len(np.unique(ids)) != held.TOTAL or clean.shape != (held.TOTAL, 2, 256):
        raise ValueError('Invalid held-out public data')
    previous = None
    if config['model_seed'] == SEEDS[0]:
        # The previous run used the same physical records and channel seed.
        previous = held.validate_predictions(Path(config['reuse_predictions']))
        if not np.array_equal(ids, previous['ids']):
            raise ValueError('Previously frozen predictions use different sample IDs')
    reader, g, star = models(config)
    frozen = [snapshot(m) for m in (reader, g, star)]
    engine = InferenceEngine(g, reuse=True, graph=True, native=False)
    dura.SEED = held.CHANNEL_SEED
    root = Path(config['output_root']); root.mkdir(parents=True, exist_ok=False)
    values = {}
    for view in held.VIEWS:
        received = np.asarray(clean) if view == 'clean' else dura.simulated(clean, ids, 'fresh_' + view)
        decisions = {key: [] for key in (('STAR_B',) if previous is not None else ROUTES)}
        with torch.inference_mode():
            for start in range(0, held.TOTAL, 128):
                x = tensor(np.ascontiguousarray(received[start:start + 128], dtype=np.float32), 'cuda:0')
                decisions['STAR_B'].extend(held.star_logits(star, x, view).argmax(1).cpu().tolist())
                if previous is None:
                    decisions['PAMF'].extend(base.logits(reader, x).argmax(1).cpu().tolist())
                    decisions['PAMF_DURA'].extend(base.logits(reader, engine(x)[0]).argmax(1).cpu().tolist())
        if previous is not None:
            for route in ('PAMF', 'PAMF_DURA'):
                values[route + '__' + view] = previous[route + '__' + view]
        for route, output in decisions.items():
            values[route + '__' + view] = np.asarray(output, dtype=np.int64)
        print('STAR_B_HELDOUT_PREDICTED', config['model_seed'], view, held.TOTAL, flush=True)
    if any(not unchanged(m, before) for m, before in zip((reader, g, star), frozen)):
        raise ValueError('Frozen model state changed')
    np.savez(root / 'predictions.npz', ids=ids, **values)
    base._write(root / 'complete.json', dict(status='ALL_PREDICTIONS_COMPLETE', count=held.TOTAL,
        routes=list(ROUTES), views=list(held.VIEWS), truth_read=False, query_fit=False))


def score_all(config):
    root = Path(config['run_root'])
    held.ROUTES = ROUTES
    # All registered models are fixed before truth is opened for any seed.
    for seed in SEEDS:
        prediction_root = root / 'readouts' / str(seed) / 'predictions'
        if not (prediction_root / 'complete.json').is_file():
            raise ValueError('All seed predictions must finish before truth is opened')
        held.validate_predictions(prediction_root)
    for seed in SEEDS:
        held.SEED = seed
        held.score(dict(prediction_output=str(root / 'readouts' / str(seed) / 'predictions'),
                        truth_path=config['truth_path'], output_root=str(root / 'readouts' / str(seed) / 'scores')))
    results = [base._read(root / 'readouts' / str(seed) / 'scores' / 'summary.json') for seed in SEEDS]
    rows = []
    for route in ROUTES:
        for view in (*held.VIEWS, 'six_practical_mean'):
            matching = [next(r for r in result['rows'] if r['route'] == route and r['view'] == view)
                        for result in results]
            row = dict(route=route, view=view, model_seeds=list(SEEDS), count=held.TOTAL)
            for metric in ('accuracy', 'macro_accuracy', 'macro_f1'):
                values = [m[metric] for m in matching]
                row[metric + '_mean'] = statistics.mean(values)
                row[metric + '_sd'] = statistics.stdev(values)
            rows.append(row)
    base._write(root / 'summary.json', dict(status='ANALYZED', receiver=held.RECEIVER,
        rows=rows, truth_last=True, previously_exposed_target=True, seeds=list(SEEDS)))
    print('STAR_B_HELDOUT_THREE_SEED_ANALYZED', flush=True)


def prepare(runtime, root):
    context = base._read(runtime['context']); handle = context['handles']['F0']
    sources = base._read(Path(runtime['project']) / 'runs' / base.PAPER / 'sources.json')
    g = context['caches']['F0']['LU']['G']
    if (g['kind'], g['roles']) != ('original_F0_LU', 'LU'):
        raise ValueError('Expected original F0 source-only DURA')
    old_root = Path(runtime['project']) / 'runs' / held.RUN
    for seed in SEEDS:
        old = sources[base.original_row(seed)]
        if old['row']['model_seed'] != seed or old['row']['method'] != 'ssl' or not old['row']['permuted']:
            raise ValueError('Unexpected frozen PAMF source')
        _, _, star_source = star_identity(runtime['project'], seed)
        common = dict(project=runtime['project'], model_seed=seed, source_contract=handle['source_contract'],
            source_output=old['source_output'], paper_row=old['row'], frozen_sources=context['runtime']['frozen_sources'],
            g=g, source_smoke=str(Path(handle['source_cache']) / 'L_s_x.npy'), star_source=star_source,
            smoke_output=str(root / f'smoke-{seed}.json'))
        pred = dict(common, public_data=str(old_root / 'data' / 'public'),
                    output_root=str(root / 'readouts' / str(seed) / 'predictions'))
        if seed == SEEDS[0]:
            pred['reuse_predictions'] = str(old_root / 'predictions')
        check_prediction_config(pred)
        base._write(root / f'smoke-config-{seed}.json', common)
        base._write(root / f'predict-{seed}.json', pred)
    base._write(root / 'score.json', dict(run_root=str(root), truth_path=str(old_root / 'data' / 'truth' / 'truth.npz')))


def dispatch(runtime):
    root = Path(runtime['run_root']); root.mkdir(parents=True, exist_ok=False); (root / 'logs').mkdir()
    prepare(runtime, root)
    state = dict(status='WAITING_FOR_SMOKE_GPU', pid=os.getpid(), code_commit=runtime['code_commit'], jobs={})
    path = root / 'pipeline_state.json'
    base._write(path, state)

    def spawn(action, seed, gpu):
        key = action if seed is None else f'{action}-{seed}'
        name = 'score.json' if seed is None else (f'smoke-config-{seed}.json' if action == 'smoke' else f'{action}-{seed}.json')
        cmd = [runtime['python'], '-u', '-m', MODULE, action, '--config', str(root / name)]
        env = dict(os.environ, PYTHONPATH=runtime['release_root'], CUDA_VISIBLE_DEVICES='' if gpu is None else str(gpu),
                   OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2')
        log = root / 'logs' / (key + '.log')
        with log.open('x') as stream:
            process = subprocess.Popen(cmd, cwd=runtime['release_root'], env=env, stdin=subprocess.DEVNULL,
                                       stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        state['jobs'][key] = dict(status='RUNNING', pid=process.pid, gpu=gpu, cwd=runtime['release_root'], argv=cmd, log=str(log))
        base._write(path, state)
        return process

    def wait_gpu():
        while True:
            available = held.available(runtime)
            if available:
                return available[0]
            time.sleep(15)

    try:
        for seed in SEEDS:
            child = spawn('smoke', seed, wait_gpu()); code = child.wait()
            state['jobs'][f'smoke-{seed}'].update(status='FAILED' if code else 'COMPLETE', exit_code=code)
            base._write(path, state)
            if code or base._read(root / f'smoke-{seed}.json')['status'] != 'PASS':
                raise RuntimeError('Source-only smoke failed')
        state['status'] = 'PREDICTING'; base._write(path, state)
        active, pending = {}, list(SEEDS)
        while active or pending:
            for seed, (child, gpu) in list(active.items()):
                code = child.poll()
                if code is not None:
                    state['jobs'][f'predict-{seed}'].update(status='FAILED' if code else 'COMPLETE', exit_code=code)
                    del active[seed]; base._write(path, state)
                    if code:
                        raise RuntimeError(f'Prediction failed for seed {seed}; remaining artifacts preserved')
            busy = {gpu for _, gpu in active.values()}
            for gpu in held.available(runtime):
                if not pending:
                    break
                if gpu not in busy:
                    seed = pending.pop(0); active[seed] = (spawn('predict', seed, gpu), gpu); busy.add(gpu)
            if active or pending:
                time.sleep(12)
        state['status'] = 'SCORING'; base._write(path, state)
        child = spawn('score', None, None); code = child.wait()
        state['jobs']['score'].update(status='FAILED' if code else 'COMPLETE', exit_code=code)
        if code or base._read(root / 'summary.json')['status'] != 'ANALYZED':
            raise RuntimeError('Independent scoring failed')
        state['status'] = 'ANALYZED'; base._write(path, state)
    except Exception as exc:
        state.update(status='FAILED', error=str(exc)); base._write(path, state)
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('dispatch', 'smoke', 'predict', 'score'))
    parser.add_argument('--config', required=True)
    args = parser.parse_args()
    config = base._read(args.config)
    {'dispatch': dispatch, 'smoke': smoke, 'predict': predict, 'score': score_all}[args.action](config)
