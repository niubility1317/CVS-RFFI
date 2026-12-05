"""Complete three-seed PAMF/PL/STAR B controls on fixed advisor splits."""
import argparse
from collections import Counter
from dataclasses import replace
from functools import lru_cache
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from . import full_cohort as base
from . import independent_receiver as resources
from . import plan as advisor_plan

RUN = '20261205-phase1-pamf-star-b-advisor-m144-r02'
MODULE = 'experiments.pamf_advisor_supplements.three_seed_matrix'
OLD_ADVISOR = advisor_plan.RUN
OLD_B = '20261127-phase1-star-b-practical-m57-r01'
ORIGINAL_SEED = 2026092701
NEW_SEEDS = (2026092702, 2026092703)
WEAK = ('leo_clear_weak', 'leo_low_elev_weak', 'leo_rain_weak')
VIEWS = (*base.VIEWS, *WEAK)
TASKS = ('cross_rx', 'cross_both')
CHANNEL_SEED = 2026120503


def rows():
    settings = [r for r in advisor_plan.matrix() if r['method'] == 'ssl']
    result = []
    for original in settings:
        for seed in NEW_SEEDS:
            for method in ('ssl', 'pl', 'star_b'):
                result.append(dict(original, method=method, model_seed=seed,
                    row_id=f"{original['setting']}-{method}-s{seed}"))
    if len(result) != 144 or len({r['row_id'] for r in result}) != 144:
        raise ValueError('Advisor matrix differs from registered 24 settings x 3 methods x 2 seeds')
    return result


def existing_rows():
    result = []
    for original in (r for r in advisor_plan.matrix() if r['method'] == 'ssl'):
        for method in ('ssl', 'pl', 'star_b'):
            result.append(dict(original, method=method, model_seed=ORIGINAL_SEED,
                row_id=f"{original['setting']}-{method}-s{ORIGINAL_SEED}"))
    return result


def previous_source(project, row):
    setting, method = row['setting'], row['method']
    if method == 'star_b':
        run, old_row = OLD_B, f'{setting}-star-b-s{ORIGINAL_SEED}'
    elif method == 'pl' and row['family'] == 'receiver_count':
        run, old_row = '20261124-phase1-pamf-advisor-adaptive-m48-r01', f'{setting}-pl-s{ORIGINAL_SEED}'
    else:
        run, old_row = OLD_ADVISOR, f'{setting}-{method}-s{ORIGINAL_SEED}'
    parent = Path(project) / 'runs' / run
    return run, old_row, parent / 'F' / old_row / 'source', parent / 'readouts' / old_row / 'predictions'


def check_prediction(config):
    base.reject_truth(config)
    if config.get('method') not in ('ssl', 'pl', 'star_b'):
        raise ValueError('Unregistered method')


@lru_cache(maxsize=1)
def weak_modules():
    # Load these two standalone files without occupying the historical F
    # release's cvsrffi package namespace.
    result = []
    for name, filename in (('_advisor_weak_controls', 'training_controls.py'),
                           ('_advisor_weak_channel', 'sat_channel.py')):
        path = Path(__file__).resolve().parents[2] / 'code' / filename
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        result.append(module)
    return result


def weak_channel(x, scenario, generator):
    import torch
    controls, simulator = weak_modules()
    kwargs = controls.sat_channel_config_for_scenario(scenario)
    kwargs.update(fs_hz=25e6, fc_hz=2.462e9)
    signal = torch.nan_to_num(x, nan=0., posinf=8., neginf=-8.).clamp(-8., 8.)
    value, _, _ = simulator.apply_sat_gnd_channel_batch(signal, simulator.SatSimConfig(**kwargs),
                                                         gen=generator, return_meta=False)
    return value.to(device=x.device, dtype=x.dtype)


def smoke(config):
    import torch
    from experiments.cric_dura_comparison.io import tensor
    from . import heldout_star_b
    heldout_star_b.smoke(config)
    pamf, _, star = heldout_star_b.models(config)
    x = tensor(np.asarray(np.load(config['source_smoke'], mmap_mode='r', allow_pickle=False)[:4], dtype=np.float32), 'cuda:0')
    with torch.inference_mode():
        for index, scenario in enumerate(WEAK):
            generator = torch.Generator(device='cuda:0').manual_seed(CHANNEL_SEED + index)
            y = weak_channel(x, scenario, generator)
            if y.shape != x.shape or not bool(torch.isfinite(y).all()):
                raise FloatingPointError('Weak LEO source-only simulation failed')
            base.logits(pamf, y); resources.star_logits(star, y, scenario)
    base._write(config['smoke_output'], dict(status='PASS', source_count=len(x), target_reads=0,
        models=['PAMF', 'STAR_B', 'DURA'], weak_views=list(WEAK)))
    print('THREE_SEED_WEAK_LEO_SOURCE_SMOKE_PASS', flush=True)


def prepare(runtime, root):
    from experiments.pamf_paper_completion.plan import make_plan, configuration
    project = Path(runtime['project'])
    old_advisor = project / 'runs' / OLD_ADVISOR
    old_b = project / 'runs' / OLD_B
    ctx = base._read(runtime['context'])
    references = {r['row_id']: r for r in make_plan()['rows']}
    for row in rows():
        setting, seed, name, method = row['setting'], row['model_seed'], row['row_id'], row['method']
        old_key = f'{setting}-ssl-s{ORIGINAL_SEED}'
        prior_score = base._read(old_advisor / 'configs' / f'score__{old_key}.json')
        contract_path = old_advisor / 'data' / setting / 'source_contract.json'
        contract = base._read(contract_path)
        if (contract['counts'] != row['counts'] or contract['source_rxs'] != row['source_rxs']
                or contract['source_days'] != row['source_days'] or contract['checkpoint_init'] != 'scratch_only'
                or contract['target_access_before_freeze'] or contract['U_TX_truth_read']):
            raise ValueError(f'Invalid source roles for {setting}')
        source = root / 'F' / name / 'source'
        dest = root / 'readouts' / name
        if method == 'star_b':
            prior = old_b / 'configs' / f'train__{setting}-star-b-s{ORIGINAL_SEED}.json'
            train = base._read(prior)
            pairs = base._read(Path(train['pairs']) / 'complete.json')
            if (train['variant'] != 'cross-rx-label-anchor' or Path(train['source_cache']) != contract_path.parent
                    or any(pairs[k] for k in ('U_TX_truth_read', 'target_read', 'validation_used'))):
                raise ValueError('STAR B source/pair contract differs')
            train.update(run_id=RUN, row_id=name, model_seed=seed, code_commit=runtime['code_commit'], source_output=str(source))
            paper_row = None
        else:
            template = 'labeled_1pct' if row['family'] == 'label_budget' else 'main_split'
            suffix = 'permuted' if method == 'ssl' else 'ordered'
            ref_key = f'{template}-factorial-{method}-full-{suffix}-s{seed}'
            reference = references[ref_key]
            train = configuration(ctx, reference, runtime['project'], runtime['code_commit'])
            paper_row = dict(reference, row_id=name, protocol_id=setting)
            train.update(run_id=RUN, protocol_id=setting, row_id=name, paper_row=paper_row,
                source_rxs=row['source_rxs'], source_days=row['source_days'], source_cache=str(contract_path.parent),
                source_contract=str(contract_path), output_root=str(source), frozen_sources=ctx['runtime']['frozen_sources'])
        common = dict(run_id=RUN, row_id=name, model_seed=seed, protocol_id=setting, method=method,
            source_contract=str(contract_path), source_output=str(source), paper_row=paper_row,
            frozen_sources=ctx['runtime']['frozen_sources'], classes=contract['classes'],
            source_days=row['source_days'], readouts=['raw'], views=list(VIEWS),
            tests={t: {'views_root': prior_score['tests'][t]['views_root']} for t in TASKS},
            output_root=str(dest / 'predictions'))
        check_prediction(common)
        score = dict(run_id=RUN, row_id=name, model_seed=seed, protocol_id=setting, classes=contract['classes'],
            source_days=row['source_days'], readouts=['raw'], views=list(VIEWS),
            tests={t: prior_score['tests'][t] for t in TASKS}, prediction_output=common['output_root'],
            output_root=str(dest / 'scores'))
        for action, config in (('train', train), ('predict', common), ('score', score)):
            base._write(root / 'configs' / f'{action}__{name}.json', config)
    for row in existing_rows():
        setting, seed, name, method = row['setting'], row['model_seed'], row['row_id'], row['method']
        run, old_name, source, previous = previous_source(project, row)
        original = base._read(source / 'complete.json')
        prior_score = base._read(old_advisor / 'configs' / f'score__{setting}-ssl-s{ORIGINAL_SEED}.json')
        contract_path = old_advisor / 'data' / setting / 'source_contract.json'
        contract = base._read(contract_path)
        if (contract['counts'] != row['counts'] or contract['source_rxs'] != row['source_rxs']
                or contract['source_days'] != row['source_days'] or contract['checkpoint_init'] != 'scratch_only'
                or contract['target_access_before_freeze'] or contract['U_TX_truth_read']):
            raise ValueError('Existing source contract differs')
        paper_row = None if method == 'star_b' else original['config']['paper_row']
        dest = root / 'readouts' / name
        prediction = dict(run_id=RUN, row_id=name, model_seed=seed, protocol_id=setting, method=method,
            source_contract=str(contract_path), source_output=str(source), paper_row=paper_row,
            source_identity=dict(run_id=run, row_id=old_name), reuse_predictions=str(previous),
            frozen_sources=ctx['runtime']['frozen_sources'], classes=contract['classes'], source_days=row['source_days'],
            readouts=['raw'], views=list(VIEWS), tests={t: {'views_root': prior_score['tests'][t]['views_root']} for t in TASKS},
            output_root=str(dest / 'predictions'))
        check_prediction(prediction)
        score_config = dict(run_id=RUN, row_id=name, model_seed=seed, protocol_id=setting, classes=contract['classes'],
            source_days=row['source_days'], readouts=['raw'], views=list(VIEWS),
            tests={t: prior_score['tests'][t] for t in TASKS}, prediction_output=prediction['output_root'],
            output_root=str(dest / 'scores'))
        base._write(root / 'configs' / f'predict__{name}.json', prediction)
        base._write(root / 'configs' / f'score__{name}.json', score_config)
    context_smoke = base._read(project / 'runs' / '20261205-phase1-heldrx24-12-star-b-m3-r01' /
                               'smoke-config-2026092701.json')
    context_smoke['smoke_output'] = str(root / 'smoke.json')
    base._write(root / 'configs' / 'smoke.json', context_smoke)


def train(config):
    if config['run_id'] != RUN:
        raise ValueError('Wrong training run')
    if config['row_id'].split('-')[-2] == 'star_b':
        from experiments.practical_full_2x2.compat import numerical_policy
        from experiments.star_pamf_practical.training import RECIPE, train as fit
        numerical_policy()
        return fit(config, cfg=replace(RECIPE, cross_rx_identity_weight=.20, labeled_ce_floor=.30))
    from . import runner as advisor
    from experiments.pamf_paper_completion.runner import activate
    from experiments.pamf_paper_completion.source import train as fit
    activate(config)
    advisor.RUN = RUN
    advisor.ROWS = {r['row_id']: r for r in rows() if r['method'] in ('ssl', 'pl')}
    with advisor.training_scope():
        return fit(config)


def reader(config):
    import torch
    contract = base._read(config['source_contract'])
    folder = Path(config['source_output'])
    complete = base._read(folder / 'complete.json')
    source_identity = config.get('source_identity', dict(run_id=RUN, row_id=config['row_id']))
    if config['method'] == 'star_b':
        from experiments.practical_full_2x2.compat import numerical_policy
        from experiments.star_pamf_practical.training import new_model, forward
        numerical_policy()
        resolved = base._read(folder / 'resolved_config.json')
        if (complete['status'] != 'SOURCE_TRAINED_FROZEN' or complete['target_access']
                or complete['U_TX_truth_read'] or complete['model_seed'] != config['model_seed']
                or resolved['run_id'] != source_identity['run_id'] or resolved['row_id'] != source_identity['row_id']
                or resolved.get('variant') != 'cross-rx-label-anchor' or resolved.get('checkpoint_init') != 'scratch'
                or Path(resolved['source_cache']) != Path(config['source_contract']).parent
                or resolved['recipe']['cross_rx_identity_weight'] != .20 or resolved['recipe']['labeled_ce_floor'] != .30):
            raise ValueError('STAR B frozen source mismatch')
        payload = torch.load(complete['checkpoint'], map_location='cuda:0', weights_only=True)
        if (payload['run_id'], payload['row_id'], payload['model_seed'], payload['epoch']) != (
                source_identity['run_id'], source_identity['row_id'], config['model_seed'], 100):
            raise ValueError('STAR B checkpoint identity mismatch')
        model = resources.freeze_star(new_model('cuda:0', len(contract['classes'])), payload['state_dict'])
        return model, lambda x, view: forward(model, x, 'clean' if view == 'clean' else 'sg')[1]
    from experiments.pamf_paper_completion.runner import activate
    from experiments.pamf_paper_completion.model import load_reader
    activate(config)
    actual = complete['config']
    if (complete['status'] != 'SOURCE_FROZEN' or complete['target_access'] or complete['U_truth_read']
            or (actual['run_id'], actual['row_id'], actual['model_seed']) != (
                source_identity['run_id'], source_identity['row_id'], config['model_seed'])):
        raise ValueError('PAMF frozen source mismatch')
    model, _ = load_reader(folder, contract, config['paper_row'], 'cuda:0')
    return model, lambda x, view: model.classify_features(model.features(x))


def predict(config):
    import torch
    from experiments.cric_dura_comparison.evaluation import handle
    from experiments.cric_dura_comparison.io import tensor
    from experiments.pamf_channel_pl.restored_source import snapshot, unchanged
    check_prediction(config)
    model, classify = reader(config)
    before = snapshot(model)
    out = Path(config['output_root']); out.mkdir(parents=True, exist_ok=False)
    previous = Path(config['reuse_predictions']) if config.get('reuse_predictions') else None
    if previous is not None:
        old = base._read(previous / 'complete.json')
        identity = config['source_identity']
        if (old.get('status') != 'ALL_PREDICTIONS_COMPLETE' or old.get('truth_read') is not False
                or old.get('query_fit') is not False or old.get('run_id') != identity['run_id']
                or old.get('row_id') != identity['row_id'] or old.get('views') != list(base.VIEWS)
                or old.get('readouts') != ['raw'] or set(old.get('tests', {})) != set(TASKS)):
            raise ValueError('Previously frozen predictions differ')
    counts = {}
    for task_index, task in enumerate(TASKS):
        manifest, ids, positions = handle(config['tests'][task]['views_root'], config['classes'])
        clean = np.load(manifest['clean_ref'], mmap_mode='r', allow_pickle=False)
        values = {}
        if previous is not None:
            with np.load(previous / task / 'predictions.npz', allow_pickle=False) as archive:
                if not np.array_equal(archive['ids'], ids):
                    raise ValueError('Previously frozen physical IDs differ')
                for view in base.VIEWS:
                    value = archive['raw__' + view]
                    if (value.shape != ids.shape or value.dtype.kind not in 'iu'
                            or np.any(value < 0) or np.any(value >= len(config['classes']))):
                        raise ValueError('Previously frozen predictions are invalid')
                    values['raw__' + view] = value.copy()
        for view in VIEWS:
            if 'raw__' + view in values:
                continue
            if view in WEAK or view == 'clean':
                array = clean
            else:
                array = np.load(Path(manifest.get('observations_root', config['tests'][task]['views_root'])) /
                                (view + '.npy'), mmap_mode='r', allow_pickle=False)
            if array.ndim != 3 or array.shape[1:] != (2, 256) or array.dtype != np.float32:
                raise ValueError('Received-IQ schema differs')
            generator = None
            if view in WEAK:
                generator = torch.Generator(device='cuda:0').manual_seed(CHANNEL_SEED + task_index * len(WEAK) + WEAK.index(view))
            predictions = []
            with torch.inference_mode():
                for start in range(0, len(ids), 128):
                    selected = slice(start, start + 128) if positions is None else positions[start:start + 128]
                    x = tensor(np.ascontiguousarray(array[selected], dtype=np.float32), 'cuda:0')
                    if generator is not None:
                        x = weak_channel(x, view, generator)
                    logits = classify(x, view)
                    if logits.shape != (len(x), len(config['classes'])) or not bool(torch.isfinite(logits).all()):
                        raise FloatingPointError('Invalid frozen logits')
                    predictions.extend(logits.argmax(1).cpu().tolist())
            values['raw__' + view] = np.asarray(predictions, dtype=np.int64)
            print('THREE_SEED_PREDICTED', config['row_id'], task, view, len(ids), flush=True)
        folder = out / task; folder.mkdir(); np.savez(folder / 'predictions.npz', ids=ids, **values)
        counts[task] = dict(count=len(ids), views=list(VIEWS), readouts=['raw'])
    if not unchanged(model, before):
        raise ValueError('Frozen classifier changed')
    base._write(out / 'complete.json', dict(status='ALL_PREDICTIONS_COMPLETE', run_id=RUN, row_id=config['row_id'],
        tests=counts, views=list(VIEWS), readouts=['raw'], truth_read=False, query_fit=False))


def score(config):
    from experiments.cric_dura_comparison import evaluation
    original_views, original_tasks, original_handle = evaluation.VIEWS, evaluation.tasks, evaluation.handle
    def handle_standard(*args):
        evaluation.VIEWS = original_views
        try:
            return original_handle(*args)
        finally:
            evaluation.VIEWS = VIEWS
    evaluation.VIEWS = VIEWS
    evaluation.tasks = lambda _: list(TASKS)
    evaluation.handle = handle_standard
    try:
        return evaluation.score(config)
    finally:
        evaluation.VIEWS, evaluation.tasks, evaluation.handle = original_views, original_tasks, original_handle


def analyze(runtime, root):
    import csv
    import statistics
    from experiments.cric_dura_comparison.evaluation import DATES
    per_seed = []
    by_setting = {r['setting']: r for r in advisor_plan.matrix() if r['method'] == 'ssl'}
    for setting, row in by_setting.items():
        for method in ('ssl', 'pl', 'star_b'):
            for seed in (ORIGINAL_SEED, *NEW_SEEDS):
                folder = root / 'readouts' / f'{setting}-{method}-s{seed}'
                result = base._read(folder / 'scores' / 'scores.json')
                if result.get('truth_last') is not True or result.get('model_seed') != seed:
                    raise ValueError('Missing matching independent score')
                selected = []
                for item in result['results']:
                    endpoint = row['endpoint']
                    include = item['dimension'] == 'overall' if endpoint is None else (
                        item['dimension'] == 'date' and item['stratum'] == DATES[endpoint])
                    if include and item['readout'] == 'raw':
                        selected.append(dict(setting=setting, method=method, model_seed=seed, task=item['test'],
                            view=item['view'], count=item['count'], accuracy=item['accuracy'], macro_f1=item['macro_f1']))
                expected_views = VIEWS
                if not selected or any({r['view'] for r in selected if r['task'] == task} != set(expected_views)
                                       for task in {r['task'] for r in selected}):
                    raise ValueError('Missing scenario or date-specific score')
                per_seed.extend(selected)
                for task in {r['task'] for r in selected}:
                    six = [r for r in selected if r['task'] == task and r['view'] in base.VIEWS[1:]]
                    if len(six) != 6 or len({r['count'] for r in six}) != 1:
                        raise ValueError('Missing paired practical view')
                    per_seed.append(dict(setting=setting, method=method, model_seed=seed, task=task,
                        view='six_practical_mean', count=six[0]['count'],
                        accuracy=statistics.mean(r['accuracy'] for r in six),
                        macro_f1=statistics.mean(r['macro_f1'] for r in six)))
    groups = {}
    for row in per_seed:
        groups.setdefault((row['setting'], row['method'], row['task'], row['view']), []).append(row)
    summary = []
    for key, values in groups.items():
        wanted = {ORIGINAL_SEED, *NEW_SEEDS}
        if {r['model_seed'] for r in values} != wanted or len(values) != len(wanted) or len({r['count'] for r in values}) != 1:
            raise ValueError('Incomplete or unmatched seed group')
        item = dict(zip(('setting', 'method', 'task', 'view'), key), seed_n=len(values), count=values[0]['count'])
        for metric in ('accuracy', 'macro_f1'):
            item[metric + '_mean'] = statistics.mean(r[metric] for r in values)
            item[metric + '_sd'] = statistics.stdev(r[metric] for r in values)
        summary.append(item)
    output = root / 'analysis'; output.mkdir(exist_ok=False)
    for name, data in (('per_seed.csv', per_seed), ('summary.csv', summary)):
        with (output / name).open('x', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(data[0])); writer.writeheader(); writer.writerows(data)
    base._write(output / 'complete.json', dict(status='ANALYZED', settings=24, methods=3, model_seeds=3,
        original_seven_view_seed_n=3, new_weak_view_seed_n=3, target_feedback_forbidden=True))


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
        env = dict(os.environ, PYTHONPATH=runtime['release_root'],
            CUDA_VISIBLE_DEVICES='' if gpu is None else str(gpu), OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2')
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
        child, item = launch('smoke', None, available[0]); rc = child.wait()
        item.update(status='COMPLETE' if not rc else 'FAILED', exit_code=rc)
        if rc or base._read(root / 'smoke.json')['status'] != 'PASS':
            raise RuntimeError('Real-checkpoint source smoke failed')
        next_stage = {'train': 'predict', 'predict': 'score', 'score': 'SCORED'}
        turn = 0
        state['status'] = 'RUNNING'
        while active or any(s in next_stage for s in stages.values()):
            for name, (child, info) in list(active.items()):
                rc = child.poll()
                if rc is None:
                    continue
                stage = stages[name]; del active[name]
                status_file = (root / 'F' / name / 'source' / 'complete.json' if stage == 'train' else
                               root / 'readouts' / name / ('predictions' if stage == 'predict' else 'scores') / 'complete.json')
                expected = ('SOURCE_TRAINED_FROZEN' if '-star_b-' in name else 'SOURCE_FROZEN') if stage == 'train' else (
                    'ALL_PREDICTIONS_COMPLETE' if stage == 'predict' else 'SCORED_COMPLETE')
                ok = rc == 0 and status_file.is_file() and base._read(status_file).get('status') == expected
                info.update(status='COMPLETE' if ok else 'FAILED', exit_code=rc)
                stages[name] = next_stage[stage] if ok else 'FAILED'
                if not ok:
                    failed[name] = dict(info)
            if not failed:
                busy = {info['gpu'] for _, info in active.values()}
                available = [g for g in resources.available(runtime) if g not in busy]
                if None not in busy:
                    scorer = next((name for name, stage in stages.items() if stage == 'score' and name not in active), None)
                    if scorer is not None:
                        active[scorer] = launch('score', scorer, None)
                for gpu in available:
                    candidates = [(name, stage) for name, stage in stages.items()
                                  if stage in ('train', 'predict') and name not in active]
                    if not candidates:
                        break
                    wanted = ('train', 'predict')[turn % 2]; turn += 1
                    name, stage = next(((name, stage) for name, stage in candidates if stage == wanted), candidates[0])
                    active[name] = launch(stage, name, gpu)
            state.update(status='PARTIAL_TECHNICAL_FAILURE' if failed else 'RUNNING',
                         stages=dict(Counter(stages.values())), failed=failed, updated_at=time.time())
            base._write(path, state)
            if failed and not active:
                return
            if active or any(s in next_stage for s in stages.values()):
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
    args = parser.parse_args(); config = base._read(args.config)
    globals()[args.action](config)
