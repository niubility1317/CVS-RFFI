"""Add two PAMF classifier seeds to fixed-DURA stress and channel panels."""
import argparse
from collections import Counter
import csv
import os
from pathlib import Path
import statistics
import subprocess
import time

from . import channel_realizations as channel
from . import full_cohort as base
from . import independent_receiver as resources

RUN = '20261205-phase1-dura-stress-channel-f3-r01'
MODULE = 'experiments.pamf_advisor_supplements.dura_three_seed'
F_SEEDS = (2026092701, 2026092702, 2026092703)
CHANNEL_SEEDS = (2026120402, 2026120403, 2026120404, 2026120405)
ORIGINAL_STRESS_RUN = '20261124-phase1-pamf-dura-advisor-s2026092701-r01'


def rows():
    return ([dict(key=f'stress-{seed}', kind='stress', model_seed=seed) for seed in F_SEEDS[1:]] +
            [dict(key=f'channel-{seed}-{ch}', kind='channel', model_seed=seed, channel_seed=ch)
             for seed in F_SEEDS[1:] for ch in CHANNEL_SEEDS])


def check_prediction(config):
    base.reject_truth(config)


def prepare(runtime, root):
    context = base._read(runtime['context']); h = context['handles']['F0']; project = Path(runtime['project'])
    sources = base._read(project / 'runs' / base.PAPER / 'sources.json')
    g = context['caches']['F0']['LU']['G']
    if (g['kind'], g['roles']) != ('original_F0_LU', 'LU'):
        raise ValueError('Expected the one fixed F0-LU DURA')
    for row in rows():
        key, seed = row['key'], row['model_seed']
        old = sources[base.original_row(seed)]
        if old['row']['model_seed'] != seed or old['row']['method'] != 'ssl' or not old['row']['permuted']:
            raise ValueError('Unexpected fixed PAMF classifier source')
        folder = root / key; folder.mkdir()
        common = dict(source_contract=h['source_contract'], source_output=old['source_output'], paper_row=old['row'],
            source_smoke=str(Path(h['source_cache']) / 'L_s_x.npy'), frozen_sources=context['runtime']['frozen_sources'], g=g,
            views={t:h['tests'][t]['views_root'] for t in base.TASKS}, output_root=str(folder / 'predictions'),
            kind=row['kind'], smoke_output=str(root / 'smoke.json'))
        if row['kind'] == 'channel':
            common.update(channel_seed=row['channel_seed'],
                original_sample=str(project / 'runs' / ORIGINAL_STRESS_RUN / 'predictions'))
        scoring = dict(kind=row['kind'], prediction_output=common['output_root'], classes=h['classes'],
            tests={t:h['tests'][t] for t in base.TASKS}, output_root=str(folder / 'scores'))
        check_prediction(common); channel.validate_score(scoring)
        base._write(root / 'configs' / f'predict-{key}.json', common)
        base._write(root / 'configs' / f'score-{key}.json', scoring)
    probe = base._read(root / 'configs' / f'predict-stress-{F_SEEDS[1]}.json')
    probe.pop('kind'); probe['smoke_output'] = str(root / 'smoke.json')
    base._write(root / 'configs' / 'smoke.json', probe)


def smoke(config):
    return channel.smoke(config)


def predict(config):
    check_prediction(config)
    if config['kind'] == 'stress':
        from . import dura
        return dura.predict(config)
    if config['kind'] == 'channel' and config['channel_seed'] in CHANNEL_SEEDS:
        channel.SEEDS = CHANNEL_SEEDS
        return channel.predict(config)
    raise ValueError('Unregistered DURA scenario')


def score(config):
    channel.validate_score(config)
    if config['kind'] == 'stress':
        from . import dura
        return dura.score(config)
    if config['kind'] == 'channel':
        return channel.score(config)
    raise ValueError('Unregistered DURA scoring row')


def analyze(runtime, root):
    project = Path(runtime['project'])
    per_seed = []
    for kind in ('stress', 'channel'):
        conditions = ('original',) if kind == 'stress' else CHANNEL_SEEDS
        for condition in conditions:
            for seed in F_SEEDS:
                if seed == F_SEEDS[0]:
                    if kind == 'stress':
                        scores = project / 'runs' / ORIGINAL_STRESS_RUN / 'scores' / 'scores.csv'
                    else:
                        old = ('20261204-phase1-dura-channel-repeats-m2-r01' if condition in CHANNEL_SEEDS[:2]
                               else '20261204-phase1-dura-channel-extra-m2-r01')
                        scores = project / 'runs' / old / str(condition) / 'scores' / 'scores.csv'
                else:
                    key = f'stress-{seed}' if kind == 'stress' else f'channel-{seed}-{condition}'
                    scores = root / key / 'scores' / 'scores.csv'
                with scores.open(encoding='utf-8', newline='') as stream:
                    records = list(csv.DictReader(stream))
                for r in records:
                    if r['dimension'] == 'overall':
                        per_seed.append(dict(kind=kind, condition=condition, model_seed=seed, task=r['task'],
                            panel=r['panel'], route=r['route'], count=int(r['count']),
                            accuracy=float(r['accuracy']), macro_f1=float(r['macro_f1'])))
    groups = {}
    for row in per_seed:
        groups.setdefault((row['kind'], row['condition'], row['task'], row['panel'], row['route']), []).append(row)
    summary = []
    for key, values in groups.items():
        if {r['model_seed'] for r in values} != set(F_SEEDS) or len(values) != 3 or len({r['count'] for r in values}) != 1:
            raise ValueError('Three matched classifier seeds required for each DURA cell')
        entry = dict(zip(('kind', 'condition', 'task', 'panel', 'route'), key), seed_n=3, count=values[0]['count'])
        for metric in ('accuracy', 'macro_f1'):
            entry[metric + '_mean'] = statistics.mean(r[metric] for r in values)
            entry[metric + '_sd'] = statistics.stdev(r[metric] for r in values)
        summary.append(entry)
    output = root / 'analysis'; output.mkdir(exist_ok=False)
    for name, data in (('per_seed.csv', per_seed), ('summary.csv', summary)):
        with (output / name).open('x', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(data[0])); writer.writeheader(); writer.writerows(data)
    base._write(output / 'complete.json', dict(status='ANALYZED', classifier_seeds=list(F_SEEDS),
        fixed_DURA='original_F0_LU_v1', channel_seeds=list(CHANNEL_SEEDS), truth_last=True))


def dispatch(runtime):
    root = Path(runtime['run_root']); root.mkdir(parents=True, exist_ok=False)
    (root / 'logs').mkdir(); (root / 'configs').mkdir()
    state = dict(status='PREPARING', pid=os.getpid(), code_commit=runtime['code_commit'], jobs={})
    path = root / 'pipeline_state.json'; base._write(path, state)
    prepare(runtime, root)
    stages = {r['key']: 'predict' for r in rows()}; active = {}; failed = {}

    def launch(action, key, gpu):
        job = action if key is None else action + '-' + key
        config = root / 'configs' / ('smoke.json' if key is None else job + '.json')
        command = [runtime['python'], '-u', '-m', MODULE, action, '--config', str(config)]
        env = dict(os.environ, PYTHONPATH=runtime['release_root'], CUDA_VISIBLE_DEVICES='' if gpu is None else str(gpu),
                   OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2')
        log = root / 'logs' / (job + '.log')
        with log.open('x') as stream:
            child = subprocess.Popen(command, cwd=runtime['release_root'], env=env, stdin=subprocess.DEVNULL,
                stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        info = dict(status='RUNNING', pid=child.pid, gpu=gpu, cwd=runtime['release_root'], argv=command, log=str(log))
        state['jobs'][job] = info; base._write(path, state)
        return child, info

    try:
        state['status'] = 'WAITING_FOR_SMOKE_GPU'; base._write(path, state)
        while not (available := resources.available(runtime)):
            time.sleep(15)
        child, info = launch('smoke', None, available[0]); rc = child.wait()
        info.update(status='COMPLETE' if not rc else 'FAILED', exit_code=rc)
        if rc or base._read(root / 'smoke.json')['status'] != 'PASS':
            raise RuntimeError('Fixed-DURA real-checkpoint source smoke failed')
        next_stage = {'predict':'score', 'score':'SCORED'}
        while active or any(s in next_stage for s in stages.values()):
            for key, (child, info) in list(active.items()):
                rc = child.poll()
                if rc is None: continue
                stage = stages[key]; del active[key]
                artifact = root / key / ('predictions' if stage == 'predict' else 'scores') / 'complete.json'
                expected = 'ALL_PREDICTIONS_COMPLETE' if stage == 'predict' else 'SCORED_COMPLETE'
                ok = rc == 0 and artifact.is_file() and base._read(artifact).get('status') == expected
                info.update(status='COMPLETE' if ok else 'FAILED', exit_code=rc)
                stages[key] = next_stage[stage] if ok else 'FAILED'
                if not ok: failed[key] = info
            if not failed:
                busy = {info['gpu'] for _, info in active.values()}
                scorer = next((k for k, s in stages.items() if s == 'score' and k not in active), None)
                if scorer is not None and None not in busy:
                    active[scorer] = launch('score', scorer, None)
                for gpu in resources.available(runtime):
                    if gpu in busy: continue
                    key = next((k for k, s in stages.items() if s == 'predict' and k not in active), None)
                    if key is None: break
                    active[key] = launch('predict', key, gpu); busy.add(gpu)
            state.update(status='PARTIAL_TECHNICAL_FAILURE' if failed else 'RUNNING',
                         stages=dict(Counter(stages.values())), failed=failed, updated_at=time.time())
            base._write(path, state)
            if failed and not active: return
            if active or any(s in next_stage for s in stages.values()): time.sleep(15)
        state['status'] = 'ANALYZING'; base._write(path, state)
        analyze(runtime, root)
        state['status'] = 'ANALYZED'; base._write(path, state)
    except Exception as exc:
        state.update(status='FAILED', error=str(exc)); base._write(path, state)
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('dispatch', 'smoke', 'predict', 'score'))
    parser.add_argument('--config', required=True)
    args = parser.parse_args(); globals()[args.action](base._read(args.config))
