"""Complete distinct advisor adaptive PAMF profiles with three F seeds."""
import argparse
from collections import Counter
import csv
import os
from pathlib import Path
import statistics
import subprocess
import time

import numpy as np

from . import adaptive_profiles as profiles
from . import full_cohort as base
from . import independent_receiver as resources
from . import plan as advisor_plan
from . import three_seed_matrix as matrix

RUN = '20261205-phase1-pamf-adaptive-advisor-f3-r01'
MODULE = 'experiments.pamf_advisor_supplements.adaptive_three_seed'
OLD_RUN = profiles.RUN
DEPENDENCY_RELEASE = profiles.SOURCE_RELEASE
PARENT_RUN = matrix.RUN


def active_settings():
    active = []
    for original in (r for r in advisor_plan.matrix() if r['method'] == 'ssl'):
        setting, count = original['setting'], original['n_source_rx']
        cells = original['counts']['L_s'] / (count * len(original['source_days']) * 6)
        profile = ('fusion_rx_balance' if setting == 'budget3150' else
                   'single_rx_hybrid' if original['family'] == 'receiver_count' and count == 1 else
                   'six_rx_same_day' if original['family'] == 'receiver_count' and count == 6 else 'original_fallback')
        early = cells < 14
        if profile != 'original_fallback' or early:
            active.append(dict(original, method='adaptive', profile=profile, early_anchor=early, reuse=False))
    if len(active) != 9:
        raise ValueError('Expected nine distinct adaptive advisor settings')
    return active


def rows():
    return [dict(r, model_seed=seed, row_id=f"{r['setting']}-adaptive-s{seed}")
            for r in active_settings() for seed in matrix.NEW_SEEDS]


def existing_rows():
    return [dict(r, model_seed=matrix.ORIGINAL_SEED,
                 row_id=f"{r['setting']}-adaptive-s{matrix.ORIGINAL_SEED}") for r in active_settings()]


def prepare(runtime, root):
    project = Path(runtime['project']); parent = project / 'runs' / matrix.RUN
    dependency = project / 'releases' / DEPENDENCY_RELEASE
    if not (dependency / 'experiments').is_dir():
        raise ValueError('Original adaptive profile source release missing')
    for row in rows():
        setting, seed, name = row['setting'], row['model_seed'], row['row_id']
        old_name = f'{setting}-ssl-s{seed}'
        train = base._read(parent / 'configs' / f'train__{old_name}.json')
        pred = base._read(parent / 'configs' / f'predict__{old_name}.json')
        score_config = base._read(parent / 'configs' / f'score__{old_name}.json')
        prefix = parent / 'F' / old_name / 'source' / 'segment20'
        source = root / 'F' / name / 'source'; dest = root / 'readouts' / name
        paper_row = dict(train['paper_row'], row_id=name)
        train.update(run_id=RUN, row_id=name, paper_row=paper_row, advisor_row=row,
            algorithm_id='pamf_advisor_adaptive_profiles_v1', output_root=str(source),
            shared_prefix=str(prefix), adaptive_dependency_release=str(dependency), code_commit=runtime['code_commit'])
        pred.update(run_id=RUN, row_id=name, paper_row=paper_row, source_output=str(source),
                    output_root=str(dest / 'predictions'))
        score_config.update(run_id=RUN, row_id=name, prediction_output=pred['output_root'], output_root=str(dest / 'scores'))
        matrix.check_prediction(pred)
        for action, config in (('train', train), ('predict', pred), ('score', score_config)):
            base._write(root / 'configs' / f'{action}__{name}.json', config)
    old_run = project / 'runs' / OLD_RUN
    for row in existing_rows():
        name, setting = row['row_id'], row['setting']
        source = old_run / 'F' / name / 'source'
        complete = base._read(source / 'complete.json')
        old_base = parent / 'configs' / f'predict__{setting}-ssl-s{matrix.ORIGINAL_SEED}.json'
        pred = base._read(old_base)
        score_config = base._read(parent / 'configs' / f'score__{setting}-ssl-s{matrix.ORIGINAL_SEED}.json')
        dest = root / 'readouts' / name
        pred.update(run_id=RUN, row_id=name, source_output=str(source), paper_row=complete['config']['paper_row'],
                    source_identity=dict(run_id=OLD_RUN, row_id=name),
                    reuse_predictions=str(old_run / 'readouts' / name / 'predictions'),
                    output_root=str(dest / 'predictions'))
        score_config.update(run_id=RUN, row_id=name, prediction_output=pred['output_root'], output_root=str(dest / 'scores'))
        matrix.check_prediction(pred)
        base._write(root / 'configs' / f'predict__{name}.json', pred)
        base._write(root / 'configs' / f'score__{name}.json', score_config)
    probe = base._read(root / 'configs' / f'predict__{existing_rows()[0]["row_id"]}.json')
    probe['smoke_output'] = str(root / 'smoke.json')
    probe['run_root'] = str(root)
    base._write(root / 'configs' / 'smoke.json', probe)


def activate_adaptive(config):
    from experiments.pamf_paper_completion.runner import activate
    activate(config)
    import experiments
    source = str(Path(config['adaptive_dependency_release']) / 'experiments')
    if source not in experiments.__path__:
        experiments.__path__.append(source)
    profiles.RUN, profiles.BASE, profiles.matrix = RUN, matrix.RUN, rows


def smoke(config):
    import torch
    from experiments.cric_dura_comparison.io import tensor
    matrix.RUN = RUN
    model, classify = matrix.reader(config)
    x = tensor(np.asarray(np.load(Path(config['source_contract']).parent / 'L_s_x.npy', mmap_mode='r', allow_pickle=False)[:4],
                          dtype=np.float32), 'cuda:0')
    with torch.inference_mode():
        for index, name in enumerate(('clean', *matrix.WEAK)):
            y = x if name == 'clean' else matrix.weak_channel(x, name, torch.Generator(device='cuda:0').manual_seed(matrix.CHANNEL_SEED + index - 1))
            logits = classify(y, name)
            if logits.shape != (4, 6) or not bool(torch.isfinite(logits).all()):
                raise FloatingPointError('Adaptive source-only checkpoint smoke failed')
    seen = set()
    for row in rows():
        key = (row['profile'], row['early_anchor'])
        if key in seen: continue
        seen.add(key)
        training = base._read(Path(config['run_root']) / 'configs' / f"train__{row['row_id']}.json")
        # matrix.RUN was changed for the frozen-reader smoke; restore the
        # actual same-seed prefix owner for the training contract.
        matrix.RUN = PARENT_RUN
        activate_adaptive(training)
        training = profiles.active_config(dict(training, hard_pl_smoke=True,
                                               epoch_offset=20, step_offset=4440, segment_epochs=10))
        with profiles.scope(training, {'model': model}, True, bank=None):
            pass
    base._write(config['smoke_output'], dict(status='PASS', source_count=4, target_reads=0, weak_views=list(matrix.WEAK)))
    print('ADAPTIVE_REAL_CHECKPOINT_NO_QUERY_SMOKE_PASS', flush=True)


def train(config):
    activate_adaptive(config)
    return profiles.train(config)


def predict(config):
    matrix.RUN = RUN
    return matrix.predict(config)


def score(config):
    return matrix.score(config)


def analyze(runtime, root):
    from experiments.cric_dura_comparison.evaluation import DATES
    records = []
    active = {row['setting'] for row in active_settings()}
    all_settings = [row for row in advisor_plan.matrix() if row['method'] == 'ssl']
    parent = Path(runtime['project']) / 'runs' / matrix.RUN
    for item in all_settings:
        setting = item['setting']
        for seed in (matrix.ORIGINAL_SEED, *matrix.NEW_SEEDS):
            name = f'{setting}-adaptive-s{seed}' if setting in active else f'{setting}-ssl-s{seed}'
            folder = root if setting in active else parent
            result = base._read(folder / 'readouts' / name / 'scores' / 'scores.json')
            if result.get('truth_last') is not True or result.get('model_seed') != seed:
                raise ValueError('Missing matching truth-last adaptive score')
            selected = []
            for r in result['results']:
                endpoint = item['endpoint']
                include = r['dimension'] == 'overall' if endpoint is None else (
                    r['dimension'] == 'date' and r['stratum'] == DATES[endpoint])
                if include and r['readout'] == 'raw':
                    selected.append(dict(setting=setting, model_seed=seed, task=r['test'], view=r['view'],
                                         count=r['count'], accuracy=r['accuracy'], macro_f1=r['macro_f1']))
            if not selected or any({r['view'] for r in selected if r['task'] == task} != set(matrix.VIEWS)
                                   for task in {r['task'] for r in selected}):
                raise ValueError('Missing adaptive scenario or date result')
            records.extend(selected)
            for task in {r['task'] for r in selected}:
                six = [r for r in selected if r['task'] == task and r['view'] in base.VIEWS[1:]]
                if len(six) != 6: raise ValueError('Missing practical views')
                records.append(dict(setting=setting, model_seed=seed, task=task, view='six_practical_mean',
                    count=six[0]['count'], accuracy=statistics.mean(r['accuracy'] for r in six),
                    macro_f1=statistics.mean(r['macro_f1'] for r in six)))
    groups = {}
    for r in records:
        groups.setdefault((r['setting'], r['task'], r['view']), []).append(r)
    summary = []
    for key, values in groups.items():
        if {v['model_seed'] for v in values} != {matrix.ORIGINAL_SEED, *matrix.NEW_SEEDS} or len({v['count'] for v in values}) != 1:
            raise ValueError('Three matched adaptive seeds required')
        row = dict(zip(('setting', 'task', 'view'), key), count=values[0]['count'], seed_n=3)
        for metric in ('accuracy', 'macro_f1'):
            row[metric + '_mean'] = statistics.mean(v[metric] for v in values)
            row[metric + '_sd'] = statistics.stdev(v[metric] for v in values)
        summary.append(row)
    output = root / 'analysis'; output.mkdir(exist_ok=False)
    for name, data in (('per_seed.csv', records), ('summary.csv', summary)):
        with (output / name).open('x', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(data[0])); writer.writeheader(); writer.writerows(data)
    base._write(output / 'complete.json', dict(status='ANALYZED', settings=24, active_settings=9, model_seeds=3,
        fallback_settings=15, fallback_source=matrix.RUN, truth_last=True))


def dispatch(runtime):
    root = Path(runtime['run_root']); root.mkdir(parents=True, exist_ok=False); (root / 'logs').mkdir()
    state = dict(status='PREPARING', pid=os.getpid(), code_commit=runtime['code_commit'], jobs={})
    path = root / 'pipeline_state.json'; base._write(path, state)
    prepare(runtime, root)
    stages = {r['row_id']: 'train' for r in rows()}
    stages.update({r['row_id']: 'predict' for r in existing_rows()})
    active, failed = {}, {}

    def launch(action, name, gpu):
        key = action if name is None else f'{action}__{name}'
        config = root / 'configs' / ('smoke.json' if name is None else key + '.json')
        command = [runtime['python'], '-u', '-m', MODULE, action, '--config', str(config)]
        env = dict(os.environ, PYTHONPATH=runtime['release_root'], CUDA_VISIBLE_DEVICES='' if gpu is None else str(gpu),
                   OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2')
        log = root / 'logs' / (key + '.log')
        with log.open('x') as stream:
            child = subprocess.Popen(command, cwd=runtime['release_root'], env=env, stdin=subprocess.DEVNULL,
                stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        info = dict(status='RUNNING', pid=child.pid, gpu=gpu, cwd=runtime['release_root'], argv=command, log=str(log))
        state['jobs'][key] = info; base._write(path, state)
        return child, info

    try:
        state['status'] = 'WAITING_FOR_SMOKE_GPU'; base._write(path, state)
        while not (available := resources.available(runtime)):
            time.sleep(15)
        child, info = launch('smoke', None, available[0]); rc = child.wait()
        info.update(status='COMPLETE' if not rc else 'FAILED', exit_code=rc)
        if rc or base._read(root / 'smoke.json')['status'] != 'PASS':
            raise RuntimeError('Adaptive source-only smoke failed')
        next_stage = {'train':'predict', 'predict':'score', 'score':'SCORED'}; turn = 0
        while active or any(s in next_stage for s in stages.values()):
            for name, (child, info) in list(active.items()):
                rc = child.poll()
                if rc is None: continue
                stage = stages[name]; del active[name]
                artifact = (root / 'F' / name / 'source' / 'complete.json' if stage == 'train' else
                            root / 'readouts' / name / ('predictions' if stage == 'predict' else 'scores') / 'complete.json')
                expected = {'train':'SOURCE_FROZEN', 'predict':'ALL_PREDICTIONS_COMPLETE', 'score':'SCORED_COMPLETE'}[stage]
                ok = rc == 0 and artifact.is_file() and base._read(artifact).get('status') == expected
                info.update(status='COMPLETE' if ok else 'FAILED', exit_code=rc)
                stages[name] = next_stage[stage] if ok else 'FAILED'
                if not ok: failed[name] = info
            parent_state = base._read(Path(runtime['project']) / 'runs' / matrix.RUN / 'pipeline_state.json')
            if parent_state['status'] in ('FAILED', 'PARTIAL_TECHNICAL_FAILURE'):
                for name, stage in stages.items():
                    if stage == 'train' and name not in active:
                        prefix = base._read(root / 'configs' / f'train__{name}.json')['shared_prefix']
                        if not (Path(prefix) / 'complete.json').is_file():
                            stages[name] = 'BLOCKED_PARENT'
            if not failed:
                busy = {info['gpu'] for _, info in active.values()}
                scorer = next((n for n, s in stages.items() if s == 'score' and n not in active), None)
                if scorer is not None and None not in busy: active[scorer] = launch('score', scorer, None)
                for gpu in resources.available(runtime):
                    if gpu in busy: continue
                    candidates = []
                    for name, stage in stages.items():
                        if name in active or stage not in ('train', 'predict'): continue
                        if stage == 'train':
                            prefix = base._read(root / 'configs' / f'train__{name}.json')['shared_prefix']
                            if not (Path(prefix) / 'complete.json').is_file(): continue
                        candidates.append((name, stage))
                    if not candidates: break
                    wanted = ('train', 'predict')[turn % 2]; turn += 1
                    name, stage = next(((n, s) for n, s in candidates if s == wanted), candidates[0])
                    active[name] = launch(stage, name, gpu); busy.add(gpu)
            state.update(status='PARTIAL_TECHNICAL_FAILURE' if failed else 'RUNNING',
                         stages=dict(Counter(stages.values())), failed=failed, updated_at=time.time())
            base._write(path, state)
            if failed and not active: return
            if active or any(s in next_stage for s in stages.values()): time.sleep(15)
        if any(s == 'BLOCKED_PARENT' for s in stages.values()):
            state['status'] = 'BLOCKED_PARENT'; base._write(path, state); return
        fallback = {r['setting'] for r in advisor_plan.matrix() if r['method'] == 'ssl'} - {
            r['setting'] for r in active_settings()}
        parent = Path(runtime['project']) / 'runs' / matrix.RUN
        while True:
            missing = [f'{setting}-ssl-s{seed}' for setting in fallback
                       for seed in (matrix.ORIGINAL_SEED, *matrix.NEW_SEEDS)
                       if not (parent / 'readouts' / f'{setting}-ssl-s{seed}' / 'scores' / 'complete.json').is_file()]
            if not missing: break
            parent_state = base._read(parent / 'pipeline_state.json')
            if parent_state['status'] in ('FAILED', 'PARTIAL_TECHNICAL_FAILURE'):
                state.update(status='BLOCKED_PARENT', missing_fallback=missing); base._write(path, state); return
            state.update(status='WAITING_FOR_FALLBACK_SCORES', missing_fallback=len(missing)); base._write(path, state)
            time.sleep(15)
        state['status'] = 'ANALYZING'; base._write(path, state)
        analyze(runtime, root)
        state['status'] = 'ANALYZED'; base._write(path, state)
    except Exception as exc:
        state.update(status='FAILED', error=str(exc)); base._write(path, state)
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('dispatch', 'smoke', 'train', 'predict', 'score'))
    parser.add_argument('--config', required=True)
    args = parser.parse_args(); globals()[args.action](base._read(args.config))
