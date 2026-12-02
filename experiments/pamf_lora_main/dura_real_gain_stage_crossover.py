"""Compare the two frozen stage conditioners on both previously exposed WiSig panels."""

import argparse
from functools import partial
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys

from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main import dura_real_gain_stage_conditioning_run as stage
from experiments.pamf_lora_main import dura_real_gain_stage_trust_run as trust
from experiments.pamf_lora_main.dura_real_gain_stage_conditioning import StageConditionedRecovery
from experiments.pamf_lora_main.dura_real_gain_stage_trust import TrustedStageRecovery


DATASET = 'wisig'
RUN = '20261202-phase1-wisig-stage-crossover-s2026120517-r01'
GPU = 1
METHODS = {'uncalibrated': (stage, StageConditionedRecovery),
           'calibrated': (trust, TrustedStageRecovery)}


def previous_pairs(rt):
    from experiments.pamf_lora_main.dura_real_gain_crossfit_screen import frozen

    runs = Path(rt['project']) / 'runs'
    originals = {name: frozen(runs / method.RUNS[DATASET], DATASET, **method.POLICY)
                 for name, (method, _) in METHODS.items()}
    a, b = (set(panel['physical_ids']) for panel, _ in originals.values())
    if len(a) != 1200 or len(b) != 1200 or a & b:
        raise ValueError('Expected the two previously exposed, disjoint WiSig panels')
    return originals


def dispatch(rt, runtime):
    root = Path(rt['run_root'])
    root.mkdir(exist_ok=False)
    try:
        installed = subprocess.check_output(
            ['nvidia-smi', '--query-gpu=index,memory.free', '--format=csv,noheader,nounits'], text=True)
        free = {int(k): int(v) for k, v in (line.split(',') for line in installed.splitlines())}
        if free[GPU] < 8192:
            raise RuntimeError('Requested N607 GPU has insufficient free memory')
        originals = previous_pairs(rt)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(GPU), OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1')
        for model, (method, _) in METHODS.items():
            panel_name, = set(METHODS) - {model}
            run = Path(rt['project']) / 'runs' / method.RUNS[DATASET]
            output = root / model
            output.mkdir()
            write(output / 'panel.json', originals[panel_name][0])
            for filename in ('fit.json', 'model.pt'):
                (output / filename).symlink_to(run / filename)
            with (output / 'predict.log').open('x', encoding='utf8') as log:
                command = [sys.executable, '-u', '-m', __spec__.name, 'predict', str(runtime), model]
                worker = subprocess.Popen(command, env=env, stdin=subprocess.DEVNULL, stdout=log,
                                          stderr=subprocess.STDOUT)
                write(root / 'state.json', dict(status='PREDICT', pid=worker.pid, gpu=GPU, model=model),
                      exclusive=False)
                if worker.wait():
                    raise RuntimeError(f'{model} prediction failed, preserve partial outputs')
        write(root / 'state.json', dict(status='PREDICTIONS_FROZEN', gpu=GPU), exclusive=False)
    except Exception as error:
        write(root / 'state.json', dict(status='FAILED', error=str(error)), exclusive=False)
        raise


def predict(rt, model):
    method, architecture = METHODS[model]
    root = Path(rt['run_root']) / model
    anchor = method.expected(DATASET)['source_anchor']
    stage.base.predict(dict(rt, run_root=str(root)), fit_contract=method.expected,
                       receivers=stage.RECEIVERS, counts=stage.COUNTS,
                       adapt=partial(architecture, anchor=anchor), routing=stage.ROUTING)


def score(rt):
    from experiments.pamf_lora_main import dura_real_gain_crossfit_screen as registered
    from experiments.pamf_lora_main import dura_real_gain_inherited_score as independent

    root = Path(rt['run_root'])
    output = root / 'diagnostic-score.json'
    if (os.environ.get('CUDA_VISIBLE_DEVICES') != '' or output.exists()
            or read(root / 'state.json')['status'] != 'PREDICTIONS_FROZEN'):
        raise ValueError('Complete blind matrix and independent CPU-only scoring required')
    originals = previous_pairs(rt)
    cross = {}
    for panel_name, (panel, _) in originals.items():
        model, = set(METHODS) - {panel_name}
        actual_panel, values = registered.frozen(root / model, DATASET, **METHODS[panel_name][0].POLICY)
        if actual_panel != panel:
            raise ValueError('Cross prediction changed the registered panel')
        cross[panel_name] = values
    results = {}
    for panel_name, (panel, diagonal) in originals.items():
        crossed = cross[panel_name]
        calibrated, uncalibrated = (diagonal, crossed) if panel_name == 'calibrated' else (crossed, diagonal)
        candidate = {v: calibrated[v] for v in registered.VIEWS}
        reference = {v: uncalibrated[v] for v in registered.VIEWS}
        results[panel_name] = independent.score_wisig(
            argparse.Namespace(project=Path(rt['project'])), panel, candidate, additional={'uncalibrated': reference})
    for result in results.values():
        result.pop('promote')
        result.pop('criterion')
    write(output, dict(status='EXPOSED_CROSSOVER_SCORED', panels=results, candidate_selection=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    for operation in ('dispatch', 'predict', 'score'):
        command = actions.add_parser(operation)
        command.add_argument('runtime', type=Path)
        if operation == 'predict':
            command.add_argument('model', choices=tuple(METHODS))
    publication = actions.add_parser('publish')
    for field in ('repo', 'output', 'context', 'ssh-config'):
        publication.add_argument('--' + field, type=Path, required=True)
    args = parser.parse_args()
    if args.action == 'publish':
        sources = tuple(PurePosixPath(m.RUNS[DATASET]) for m, _ in METHODS.values())
        stage.base.publish(args.repo, args.output, args.context, args.ssh_config, DATASET, runner=__spec__.name,
                           runs_by_dataset={DATASET: RUN}, panel_history=tuple(str(path) for path in sources),
                           additional_sources=tuple(str(path / f) for path in sources for f in ('fit.json', 'model.pt')))
        return
    rt = read(args.runtime)
    if rt['run_id'] != RUN or rt['dataset'] != DATASET:
        raise ValueError('Unexpected Practical crossover identity')
    if args.action == 'dispatch':
        dispatch(rt, args.runtime)
    elif args.action == 'predict':
        predict(rt, args.model)
    else:
        score(rt)


if __name__ == '__main__':
    main()
