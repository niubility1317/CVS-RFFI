"""Resume the advisor classifier matrix from completed, same-row artifacts."""
import argparse
from collections import Counter
from pathlib import Path
import os
import shutil
import subprocess
import time

from . import full_cohort as base
from . import independent_receiver as resources
from . import three_seed_matrix as matrix

RUN = '20261205-phase1-pamf-star-b-advisor-m144-r03'
PARENT_RUN = '20261205-phase1-pamf-star-b-advisor-m144-r02'
MODULE = 'experiments.pamf_advisor_supplements.recovery'
PREDICT_FREE_MIB = 8500
TRAIN_FREE_MIB = 16000


def _identity(done, row, seed):
    if '-star_b-' in row:
        good = (done.get('status') == 'SOURCE_TRAINED_FROZEN' and done.get('epoch') == 100
                and done.get('model_seed') == seed and done.get('target_access') is False
                and done.get('U_TX_truth_read') is False)
    else:
        cfg = done.get('config', {})
        good = (done.get('status') == 'SOURCE_FROZEN' and done.get('epoch') == 50
                and done.get('updates') == 11100 and done.get('target_access') is False
                and done.get('U_truth_read') is False and cfg.get('run_id') == PARENT_RUN
                and cfg.get('row_id') == row and cfg.get('model_seed') == seed)
    if not good:
        raise ValueError('Previous source checkpoint identity or permissions differ: ' + row)


def inspect_previous(old, row, seed):
    old = Path(old)
    out = old / 'readouts' / row
    prediction = out / 'predictions' / 'complete.json'
    score = out / 'scores' / 'complete.json'
    if prediction.is_file():
        item = base._read(prediction)
        if (item.get('status') != 'ALL_PREDICTIONS_COMPLETE' or item.get('run_id') != PARENT_RUN
                or item.get('row_id') != row or item.get('truth_read') is not False
                or item.get('query_fit') is not False):
            raise ValueError('Previous prediction identity or isolation differs: ' + row)
        if score.is_file():
            finished = base._read(score)
            result = base._read(out / 'scores' / 'scores.json')
            if (finished.get('status') != 'SCORED_COMPLETE' or finished.get('run_id') != PARENT_RUN
                    or finished.get('row_id') != row or result.get('run_id') != PARENT_RUN
                    or result.get('row_id') != row or result.get('model_seed') != seed
                    or result.get('truth_last') is not True or result.get('target_feedback_forbidden') is not True):
                raise ValueError('Previous score identity or truth-last contract differs: ' + row)
            return 'SCORED'
        return 'score'
    if score.is_file():
        raise ValueError('A score exists without its frozen predictions: ' + row)
    source = old / 'F' / row / 'source' / 'complete.json'
    if source.is_file():
        _identity(base._read(source), row, seed)
        return 'predict'
    return 'train'


def pick_action(stages, free_mib):
    if 'train' in stages and free_mib >= TRAIN_FREE_MIB:
        return 'train'
    if 'predict' in stages and free_mib >= PREDICT_FREE_MIB:
        return 'predict'
    return None


def prefix_checked(config, prefix):
    prefix = Path(prefix)
    done = base._read(prefix / 'complete.json')
    previous = done['config']
    skip = {'run_id', 'code_commit', 'output_root', 'segment_epochs', 'step_offset',
            'epoch_offset', 'parent_source', 'recovery_prefix'}
    current = {k: v for k, v in config.items() if k not in skip}
    previous_common = {k: v for k, v in previous.items() if k not in skip}
    if (previous_common != current or previous.get('run_id') != PARENT_RUN
            or done.get('status') != 'SOURCE_FROZEN' or done.get('epoch') != 20
            or done.get('updates') != 4440 or done.get('target_access') is not False
            or done.get('U_truth_read') is not False or done.get('head_fit_updates') != 0
            or previous.get('parent_source') is not None or previous.get('epoch_offset') != 0
            or previous.get('step_offset') != 0 or previous.get('segment_epochs') != 20
            or not (prefix / 'final_ssdg.pth').is_file()):
        raise ValueError('Recovered E20 is not the same source-only row and contract')
    return done


def continue_from_e20(config):
    from experiments.cric_dura_comparison.f_train import train as segment
    from experiments.cric_dura_comparison.io import read, write
    from experiments.pamf_paper_completion.model import installed
    from . import runner as advisor

    prefix = Path(config['recovery_prefix'])
    initial = prefix_checked(config, prefix)
    root = Path(config['output_root'])
    root.mkdir(parents=True, exist_ok=False)
    write(root / 'resolved_config.json', config)
    segments = [dict(folder=str(prefix), **initial)]
    previous, states, started = str(prefix), [], time.monotonic()
    for n, offset in ((10, 20), (20, 30)):
        folder = root / f'segment{offset+n}'
        cfg = dict(config, output_root=str(folder), segment_epochs=n, epoch_offset=offset,
                   step_offset=offset * 222, parent_source=previous)
        holder = {}
        enabled = config['paper_row']['learning_regime'] == 'ssl'
        with installed(cfg, holder, enabled):
            segment(cfg)
        if enabled:
            state = holder['objective'].state_dict()
            if state['calls'] != n * 222 or state['EMA_updates'] or state['U_truth_read'] or state['student_views'] != 6 * state['seen']:
                raise ValueError('Incomplete recovered SSL segment')
            write(folder / 'repl_state.json', state)
            states.append(state)
        done = read(folder / 'complete.json')
        if (done['status'] != 'SOURCE_FROZEN' or done['updates'] != n * 222
                or done['target_access'] or done['U_truth_read'] or done['head_fit_updates']):
            raise ValueError('Recovered source segment is incomplete or unauthorized')
        segments.append(dict(folder=str(folder), **done))
        previous = str(folder)
        write(root / 'progress.json', dict(status='SEGMENT_COMPLETE', epoch=offset+n, updates=(offset+n)*222), exclusive=False)
    shutil.copyfile(Path(previous) / 'final_ssdg.pth', root / 'final_ssdg.pth')
    write(root / 'source_contract.json', read(config['source_contract']))
    progress = [read(Path(s['folder']) / 'progress.json') for s in segments]
    usage = dict(plain_PL_seen=sum(s.get('PL_seen', 0) for s in progress),
                 plain_PL_accepted=sum(s.get('PL_accepted', 0) for s in progress),
                 full_SSL={k: sum(s[k] for s in states) for k in ('calls', 'seen', 'accepted', 'student_views')},
                 U_truth_read=False, EMA_updates=0)
    write(root / 'complete.json', dict(status='SOURCE_FROZEN', config=config, epoch=50, updates=11100,
          segments=segments, initialization='same_contract_scratch20_own10_own20',
          ancestors=[s['folder'] for s in segments], source_contract=config['source_contract'],
          target_access=False, U_truth_read=False, head_fit_updates=0, actual_U=usage,
          seconds=time.monotonic()-started, cumulative_training_seconds=sum(s['seconds'] for s in segments)))


def prepare(runtime, root):
    matrix.RUN = RUN
    matrix.prepare(runtime, root)
    old = Path(runtime['project']) / 'runs' / PARENT_RUN
    stages, reused = {}, {}
    for row in matrix.rows() + matrix.existing_rows():
        name, seed = row['row_id'], row['model_seed']
        stage = inspect_previous(old, name, seed)
        if stage == 'SCORED':
            target = root / 'readouts' / name / 'scores'
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(old / 'readouts' / name / 'scores', target)
            reused[name] = dict(kind='score', run_id=PARENT_RUN)
        elif stage == 'score':
            path = root / 'configs' / f'score__{name}.json'
            config = base._read(path)
            config.update(run_id=PARENT_RUN, prediction_output=str(old / 'readouts' / name / 'predictions'))
            base._write(path, config)
            reused[name] = dict(kind='prediction', run_id=PARENT_RUN)
        elif seed == matrix.ORIGINAL_SEED:
            stage = 'predict'
        elif stage == 'predict':
            path = root / 'configs' / f'predict__{name}.json'
            config = base._read(path)
            config.update(source_output=str(old / 'F' / name / 'source'),
                          source_identity=dict(run_id=PARENT_RUN, row_id=name))
            base._write(path, config)
            reused[name] = dict(kind='frozen_classifier', run_id=PARENT_RUN)
        else:
            prefix = old / 'F' / name / 'source' / 'segment20'
            if (prefix / 'complete.json').is_file():
                path = root / 'configs' / f'train__{name}.json'
                config = base._read(path)
                config['recovery_prefix'] = str(prefix)
                prefix_checked(config, prefix)
                base._write(path, config)
                reused[name] = dict(kind='source_E20_prefix', run_id=PARENT_RUN)
        stages[name] = stage
    base._write(root / 'reused.json', reused)
    return stages


def train(config):
    matrix.RUN = RUN
    if not config.get('recovery_prefix'):
        return matrix.train(config)
    from . import runner as advisor
    from experiments.pamf_paper_completion.runner import activate
    activate(config)
    advisor.RUN = RUN
    advisor.ROWS = {r['row_id']: r for r in matrix.rows() if r['method'] in ('ssl', 'pl')}
    with advisor.training_scope():
        return continue_from_e20(config)


def predict(config):
    matrix.RUN = RUN
    return matrix.predict(config)


def score(config):
    return matrix.score(config)


def smoke(config):
    return matrix.smoke(config)


def dispatch(runtime):
    root = Path(runtime['run_root'])
    root.mkdir(parents=True, exist_ok=False)
    (root / 'logs').mkdir()
    state = dict(status='PREPARING', pid=os.getpid(), code_commit=runtime['code_commit'], jobs={})
    path = root / 'pipeline_state.json'
    base._write(path, state)
    stages = prepare(runtime, root)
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
        state['jobs'][key] = info
        base._write(path, state)
        return child, info

    try:
        state['status'] = 'WAITING_FOR_SMOKE_GPU'
        base._write(path, state)
        while not (available := resources.available(dict(runtime, min_free_mib=PREDICT_FREE_MIB))):
            time.sleep(15)
        child, info = launch('smoke', None, available[0])
        rc = child.wait()
        info.update(status='COMPLETE' if not rc else 'FAILED', exit_code=rc)
        if rc or base._read(root / 'smoke.json')['status'] != 'PASS':
            raise RuntimeError('Real-checkpoint source smoke failed')
        next_stage = {'train': 'predict', 'predict': 'score', 'score': 'SCORED'}
        while active or any(s in next_stage for s in stages.values()):
            for name, (child, info) in list(active.items()):
                rc = child.poll()
                if rc is None:
                    continue
                stage = stages[name]
                del active[name]
                artifact = (root / 'F' / name / 'source' / 'complete.json' if stage == 'train' else
                            root / 'readouts' / name / ('predictions' if stage == 'predict' else 'scores') / 'complete.json')
                expected = ('SOURCE_TRAINED_FROZEN' if '-star_b-' in name else 'SOURCE_FROZEN') if stage == 'train' else (
                    'ALL_PREDICTIONS_COMPLETE' if stage == 'predict' else 'SCORED_COMPLETE')
                ok = rc == 0 and artifact.is_file() and base._read(artifact).get('status') == expected
                info.update(status='COMPLETE' if ok else 'FAILED', exit_code=rc)
                stages[name] = next_stage[stage] if ok else 'FAILED'
                if not ok:
                    failed[name] = info
            if not failed:
                busy = {info['gpu'] for _, info in active.values()}
                scorer = next((n for n, s in stages.items() if s == 'score' and n not in active), None)
                if scorer is not None and None not in busy:
                    active[scorer] = launch('score', scorer, None)
                prediction_gpus = resources.available(dict(runtime, min_free_mib=PREDICT_FREE_MIB))
                training_gpus = set(resources.available(dict(runtime, min_free_mib=TRAIN_FREE_MIB)))
                for gpu in prediction_gpus:
                    if gpu in busy:
                        continue
                    candidates = [(n, s) for n, s in stages.items() if s in ('train', 'predict') and n not in active]
                    action = pick_action([s for _, s in candidates], TRAIN_FREE_MIB if gpu in training_gpus else PREDICT_FREE_MIB)
                    if action is None:
                        continue
                    name = next(n for n, s in candidates if s == action)
                    active[name] = launch(action, name, gpu)
                    busy.add(gpu)
            state.update(status='PARTIAL_TECHNICAL_FAILURE' if failed else ('RUNNING' if active else 'WAITING_FOR_GPU'),
                         stages=dict(Counter(stages.values())), failed=failed, updated_at=time.time())
            base._write(path, state)
            if failed and not active:
                return
            if active or any(s in next_stage for s in stages.values()):
                time.sleep(15)
        state['status'] = 'ANALYZING'
        base._write(path, state)
        matrix.analyze(runtime, root)
        state['status'] = 'ANALYZED'
        base._write(path, state)
    except Exception as exc:
        state.update(status='FAILED', error=str(exc))
        base._write(path, state)
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('dispatch', 'smoke', 'train', 'predict', 'score'))
    parser.add_argument('--config', required=True)
    args = parser.parse_args()
    globals()[args.action](base._read(args.config))
