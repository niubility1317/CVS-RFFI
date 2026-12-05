"""Continue adaptive advisor rows, retaining all completed prior results."""
import argparse
from collections import Counter
from pathlib import Path
import os
import shutil
import subprocess
import time

from . import adaptive_three_seed as adaptive
from . import full_cohort as base
from . import independent_receiver as resources
from . import three_seed_matrix as matrix
from .recovery import PREDICT_FREE_MIB, TRAIN_FREE_MIB

RUN = '20261205-phase1-pamf-adaptive-advisor-f3-r02'
OLD_RUN = '20261205-phase1-pamf-adaptive-advisor-f3-r01'
PARENT_RUN = '20261205-phase1-pamf-star-b-advisor-m144-r03'
MODULE = 'experiments.pamf_advisor_supplements.adaptive_recovery'


def activate():
    adaptive.RUN, adaptive.MODULE, adaptive.PARENT_RUN = RUN, MODULE, PARENT_RUN
    matrix.RUN = PARENT_RUN


def scored(old, row, seed):
    out = Path(old) / 'readouts' / row
    score, pred = out / 'scores' / 'complete.json', out / 'predictions' / 'complete.json'
    if not score.is_file():
        return False
    if not pred.is_file():
        raise ValueError('Adaptive score lacks frozen predictions')
    s, p, result = base._read(score), base._read(pred), base._read(out / 'scores' / 'scores.json')
    if (s.get('status') != 'SCORED_COMPLETE' or s.get('run_id') != OLD_RUN or s.get('row_id') != row
            or p.get('status') != 'ALL_PREDICTIONS_COMPLETE' or p.get('run_id') != OLD_RUN
            or p.get('row_id') != row or p.get('truth_read') is not False or p.get('query_fit') is not False
            or result.get('run_id') != OLD_RUN or result.get('row_id') != row
            or result.get('model_seed') != seed or result.get('truth_last') is not True
            or result.get('target_feedback_forbidden') is not True):
        raise ValueError('Adaptive prior prediction/score identity differs')
    return True


def prepare(runtime, root):
    activate()
    adaptive.prepare(runtime, root)
    old = Path(runtime['project']) / 'runs' / OLD_RUN
    stages, reused = {}, []
    for row in adaptive.rows() + adaptive.existing_rows():
        name = row['row_id']
        if scored(old, name, row['model_seed']):
            target = root / 'readouts' / name / 'scores'
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(old / 'readouts' / name / 'scores', target)
            stages[name] = 'SCORED'
            reused.append(name)
        elif row['model_seed'] == matrix.ORIGINAL_SEED:
            stages[name] = 'predict'
        else:
            stages[name] = 'train'
    base._write(root / 'reused.json', dict(source=OLD_RUN, scored_rows=reused))
    return stages


def smoke(config):
    activate()
    return adaptive.smoke(config)


def train(config):
    activate()
    return adaptive.train(config)


def predict(config):
    activate()
    return adaptive.predict(config)


def score(config):
    return adaptive.score(config)


def dispatch(runtime):
    root = Path(runtime['run_root'])
    root.mkdir(parents=True, exist_ok=False)
    (root / 'logs').mkdir()
    state = dict(status='PREPARING', pid=os.getpid(), code_commit=runtime['code_commit'], jobs={})
    path = root / 'pipeline_state.json'
    base._write(path, state)
    stages = prepare(runtime, root)
    active, failed = {}, {}
    parent_path = Path(runtime['project']) / 'runs' / PARENT_RUN / 'pipeline_state.json'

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
            raise RuntimeError('Adaptive source-only smoke failed')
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
                expected = {'train':'SOURCE_FROZEN','predict':'ALL_PREDICTIONS_COMPLETE','score':'SCORED_COMPLETE'}[stage]
                ok = rc == 0 and artifact.is_file() and base._read(artifact).get('status') == expected
                info.update(status='COMPLETE' if ok else 'FAILED', exit_code=rc)
                stages[name] = next_stage[stage] if ok else 'FAILED'
                if not ok:
                    failed[name] = info
            parent = base._read(parent_path)
            if parent['status'] in ('FAILED', 'PARTIAL_TECHNICAL_FAILURE'):
                for name, stage in stages.items():
                    if stage == 'train' and name not in active:
                        prefix = base._read(root / 'configs' / f'train__{name}.json')['shared_prefix']
                        if not (Path(prefix) / 'complete.json').is_file():
                            stages[name] = 'BLOCKED_PARENT'
            if not failed:
                busy = {info['gpu'] for _, info in active.values()}
                busy.update(j.get('gpu') for j in parent.get('jobs', {}).values()
                            if j.get('status') == 'RUNNING' and (Path('/proc') / str(j.get('pid'))).exists())
                scorer = next((n for n, s in stages.items() if s == 'score' and n not in active), None)
                if scorer is not None and None not in busy:
                    active[scorer] = launch('score', scorer, None)
                prediction_gpus = resources.available(dict(runtime, min_free_mib=PREDICT_FREE_MIB))
                training_gpus = set(resources.available(dict(runtime, min_free_mib=TRAIN_FREE_MIB)))
                for gpu in prediction_gpus:
                    if gpu in busy:
                        continue
                    candidates = []
                    for name, stage in stages.items():
                        if name in active or stage not in ('train', 'predict'):
                            continue
                        if stage == 'train':
                            prefix = base._read(root / 'configs' / f'train__{name}.json')['shared_prefix']
                            if not (Path(prefix) / 'complete.json').is_file():
                                continue
                        candidates.append((name, stage))
                    wanted = 'train' if gpu in training_gpus and any(s == 'train' for _, s in candidates) else 'predict'
                    candidate = next(((n,s) for n,s in candidates if s == wanted), None)
                    if candidate is None:
                        continue
                    name, stage = candidate
                    active[name] = launch(stage, name, gpu)
                    busy.add(gpu)
            state.update(status='PARTIAL_TECHNICAL_FAILURE' if failed else ('RUNNING' if active else 'WAITING_FOR_PREFIX_OR_GPU'),
                         stages=dict(Counter(stages.values())), failed=failed, updated_at=time.time())
            base._write(path, state)
            if failed and not active:
                return
            if active or any(s in next_stage for s in stages.values()):
                time.sleep(15)
        if any(s == 'BLOCKED_PARENT' for s in stages.values()):
            state['status'] = 'BLOCKED_PARENT'
            base._write(path, state)
            return
        fallback = {r['setting'] for r in matrix.advisor_plan.matrix() if r['method'] == 'ssl'} - {
            r['setting'] for r in adaptive.active_settings()}
        parent_root = Path(runtime['project']) / 'runs' / PARENT_RUN
        while True:
            missing = [f'{setting}-ssl-s{seed}' for setting in fallback
                       for seed in (matrix.ORIGINAL_SEED, *matrix.NEW_SEEDS)
                       if not (parent_root / 'readouts' / f'{setting}-ssl-s{seed}' / 'scores' / 'complete.json').is_file()]
            if not missing:
                break
            parent = base._read(parent_path)
            if parent['status'] in ('FAILED', 'PARTIAL_TECHNICAL_FAILURE'):
                state.update(status='BLOCKED_PARENT', missing_fallback=missing)
                base._write(path, state)
                return
            state.update(status='WAITING_FOR_FALLBACK_SCORES', missing_fallback=len(missing))
            base._write(path, state)
            time.sleep(15)
        state['status'] = 'ANALYZING'
        base._write(path, state)
        activate()
        adaptive.analyze(runtime, root)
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
