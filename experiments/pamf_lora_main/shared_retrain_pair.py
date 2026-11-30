"""Fresh two-dataset repetitions of two previously registered shared restorers."""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path, PurePosixPath
import time
from types import SimpleNamespace

from experiments.cric_dura_comparison.io import read
from experiments.pamf_lora_main import shared_distilled_train as training
from experiments.pamf_lora_main import shared_scratch_train as source
from experiments.pamf_lora_main import shared_r17_replacement_train as r17
from experiments.pamf_lora_main import shared_r17_pair_formal as formal
from experiments.pamf_lora_main import shared_r17_pair_score_dispatch as score_dispatch
from experiments.pamf_lora_main import shared_scratch_formal_score as score
from experiments.pamf_lora_main import shared_distilled_formal as prediction
from experiments.pamf_lora_main.dura_real_gain_fit import LORA_ACTION, WISIG_PARENT
from experiments.pamf_lora_main.shared_innovation_model import SharedInnovationDura
from experiments.pamf_lora_main.shared_scratch_relaxed_model import ScratchRelaxedDuraRealGain

SEED = 2026113019
MODELS = {'extended': (ScratchRelaxedDuraRealGain, 36000, {'lora': 4, 'wisig': 16}, [1, 2]),
          'innovation': (SharedInnovationDura, 10000, {'lora': 2, 'wisig': 16}, [3, 6])}
MODULE = 'experiments.pamf_lora_main.shared_retrain_pair'


def read_allow_inflight_state(path):
    """Wait briefly for a state file that is being created or rewritten."""
    if Path(path).name != 'state.json':
        return read(path)
    deadline = time.monotonic() + 60
    while True:
        try:
            return read(path)
        except (FileNotFoundError, json.JSONDecodeError):
            if time.monotonic() >= deadline:
                raise
            time.sleep(.2)


def run_id(variant, phase):
    revision = 'r02' if (variant, phase) == ('innovation', 'formal') else 'r01'
    return f'20261130-phase1-shared-{variant}-fresh-{phase}-s{SEED}-{revision}'


@contextmanager
def train_scope(variant):
    model, steps, batch, _ = MODELS[variant]
    saved = (training.RUN, training.SEED, training.STEPS, training.ScratchRelaxedDuraRealGain,
             training.load_expert, training.restoration_teacher_name, source.BATCH)
    original_expert = training.load_expert
    try:
        training.RUN, training.SEED, training.STEPS = run_id(variant, 'train'), SEED, steps
        training.ScratchRelaxedDuraRealGain, source.BATCH = model, batch
        training.load_expert = lambda rt, dataset: r17.r17_teacher(rt, dataset) if dataset == 'wisig' else original_expert(rt, dataset)
        training.restoration_teacher_name = lambda dataset: 'WiSig source-selected R17' if dataset == 'wisig' else 'LoRa native real gain'
        yield
    finally:
        (training.RUN, training.SEED, training.STEPS, training.ScratchRelaxedDuraRealGain,
         training.load_expert, training.restoration_teacher_name, source.BATCH) = saved


@contextmanager
def formal_scope(variant):
    model, steps, _, _ = MODELS[variant]
    original = formal.VARIANTS[variant]
    candidate = SimpleNamespace(RUN=run_id(variant, 'train'), SEED=SEED, STEPS=steps)
    formal.VARIANTS[variant] = dict(candidate=candidate, model=model, wisig=candidate.RUN,
                                    formal=run_id(variant, 'formal'))
    try:
        with formal.scope(variant):
            yield
    finally:
        formal.VARIANTS[variant] = original


def dispatch(runtime):
    rt = read(runtime)
    variant, phase = rt['variant'], rt['phase']
    if phase == 'train':
        with train_scope(variant):
            source.dispatch(runtime, worker_module=MODULE, success_status='SOURCE_FROZEN')
    elif phase == 'formal':
        with formal_scope(variant):
            prediction.__spec__ = __spec__
            original = prediction.read
            try:
                prediction.read = read_allow_inflight_state
                prediction.dispatch(runtime)
            finally:
                prediction.read = original
    elif phase == 'score':
        os.environ['SHARED_R17_PAIR_VARIANT'] = variant
        with formal_scope(variant):
            original = score_dispatch.base.read
            try:
                score_dispatch.base.read = read_allow_inflight_state
                score_dispatch.base.dispatch(runtime)
            finally:
                score_dispatch.base.read = original
    else:
        raise ValueError('Unknown phase')


def worker(runtime, dataset):
    rt = read(runtime)
    if rt['phase'] == 'train':
        with train_scope(rt['variant']):
            training.worker(runtime, dataset)
    elif rt['phase'] == 'formal':
        with formal_scope(rt['variant']):
            formal.base.worker(runtime, dataset)
    else:
        raise ValueError('Unexpected worker phase')


def publish(repo, output, context, ssh_config, variant, phase):
    from experiments.pamf_lora_main.publish import release, release_commit
    ctx = read(context)
    rt = {key: ctx[key] for key in ('project', 'python', 'frozen_sources')}
    project = PurePosixPath(rt['project'])
    runs, releases = project/'runs', project/'releases'
    run = run_id(variant, phase)
    rt.update(run_id=run, variant=variant, phase=phase, runner=MODULE, code_commit=release_commit(repo),
              release_root=str(releases/f'{run}-release'), run_root=str(runs/run))
    if phase == 'train':
        rt.update(allowed_gpus=MODELS[variant][3], external_releases=[str(runs/source.LORA_GAIN),
                  str(runs/LORA_ACTION), str(runs/source.WISIG_CACHE), str(runs/WISIG_PARENT),
                  str(releases/source.REFERENCE)])
    elif phase == 'formal':
        formal_gpus = [6, 7] if variant == 'innovation' else MODELS[variant][3]
        rt.update(allowed_gpus=formal_gpus, cpu_workers=4,
                  external_releases=[str(runs/run_id(variant, 'train')), str(runs/formal.base.BASELINE),
                    str(releases/'20261122-phase1-lora-full-aligned-data-r01-release'/'data'/'target'),
                    str(runs/'20261123-phase1-wisig-r69-paired-main-m6-r01')])
    elif phase == 'score':
        exposure = project/'local_artifacts'/'shared_exposed_complementarity_20261129'/'formal_exposure.json'
        rt.update(exposure_file=str(exposure), scorer_module=MODULE,
                  external_releases=[str(runs/run_id(variant, 'formal')), str(exposure)])
    else:
        raise ValueError('Unknown phase')
    release(repo, output, rt, ssh_config, archive_extras=('tools/r17_activation_factorization.py',))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    actions.add_parser('dispatch').add_argument('runtime', type=Path)
    w = actions.add_parser('worker')
    w.add_argument('runtime', type=Path)
    w.add_argument('dataset', choices=('lora', 'wisig'))
    p = actions.add_parser('publish')
    for field in ('repo', 'output', 'context', 'ssh-config'):
        p.add_argument('--'+field, type=Path, required=True)
    p.add_argument('--variant', choices=tuple(MODELS), required=True)
    p.add_argument('--phase', choices=('train', 'formal', 'score'), required=True)
    for action, fields in (('lora', ('root', 'dataset', 'exposure-file', 'output')),
                           ('wisig', ('root', 'project', 'exposure-file', 'output'))):
        sub = actions.add_parser(action)
        for field in fields:
            sub.add_argument('--'+field, type=Path, required=True)
    local = actions.add_parser('watch-local')
    for field in ('ssh-config', 'local-root', 'dataset', 'exposure-file'):
        local.add_argument('--'+field, type=Path, required=True)
    local.add_argument('--prediction-remote', required=True)
    local.add_argument('--variant', choices=tuple(MODELS), required=True)
    args = vars(parser.parse_args())
    action = args.pop('action')
    if action in ('lora', 'wisig'):
        with formal_scope(os.environ['SHARED_R17_PAIR_VARIANT']):
            score.score(action, **args)
    elif action == 'watch-local':
        variant = args.pop('variant')
        with formal_scope(variant):
            score_dispatch.base.watch_local(**args)
    else:
        {'dispatch': dispatch, 'worker': worker, 'publish': publish}[action](**args)


if __name__ == '__main__':
    main()
