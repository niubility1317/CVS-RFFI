"""Disable the R07 echo correction while retaining the frozen source fit."""

import argparse
from functools import partial
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys

from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main import dura_real_gain_stage_echo_run as fitted
from experiments.pamf_lora_main.dura_real_gain_stage_echo import EchoRecalibratedRecovery


RUNS = {'lora': '20261202-phase1-lora-r07-echo-ablation-s2026120551-r01',
        'wisig': '20261202-phase1-wisig-r07-echo-ablation-s2026120559-r01'}
GPUS = {'lora': 3, 'wisig': 7}


class OriginalObservationRecovery(EchoRecalibratedRecovery):
    def observation_action(self, observed, coarse, local, action, sigma, trust):
        return action


def dispatch(rt, runtime):
    from experiments.pamf_lora_main.dura_real_gain_crossfit_screen import frozen

    dataset = rt['dataset']
    root = Path(rt['run_root'])
    parent = Path(rt['project']) / 'runs' / fitted.RUNS[dataset]
    root.mkdir(exist_ok=False)
    gpu = GPUS[dataset]
    try:
        memory = subprocess.check_output(
            ['nvidia-smi', '--query-gpu=index,memory.free', '--format=csv,noheader,nounits'], text=True)
        free = {int(i): int(mib) for i, mib in (line.split(',') for line in memory.splitlines())}
        if free[gpu] < 8192:
            raise RuntimeError('Insufficient GPU memory for echo ablation')
        panel, _ = frozen(parent, dataset, **fitted.POLICY)
        write(root / 'panel.json', panel)
        for name in ('model.pt', 'fit.json'):
            (root / name).symlink_to(parent / name)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1')
        cmd = [sys.executable, '-u', '-m', __spec__.name, 'predict', str(runtime)]
        with (root / 'predict.log').open('x', encoding='utf8') as log:
            worker = subprocess.Popen(cmd, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
            write(root / 'state.json', dict(status='PREDICT', pid=worker.pid, gpu=gpu), exclusive=False)
            if worker.wait():
                raise RuntimeError('Echo ablation prediction failed. Preserve partial outputs.')
        write(root / 'state.json', dict(status='PREDICTIONS_FROZEN', gpu=gpu), exclusive=False)
    except Exception as error:
        write(root / 'state.json', dict(status='FAILED', error=str(error)), exclusive=False)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    for name in ('dispatch', 'predict'):
        sub.add_parser(name).add_argument('runtime', type=Path)
    publish = sub.add_parser('publish')
    for name in ('repo', 'output', 'context', 'ssh-config'):
        publish.add_argument('--' + name, type=Path, required=True)
    publish.add_argument('--dataset', choices=tuple(RUNS), required=True)
    args = parser.parse_args()
    if args.action == 'publish':
        d = args.dataset
        parent = PurePosixPath(fitted.RUNS[d])
        fitted.base.publish(args.repo, args.output, args.context, args.ssh_config, d,
                            runner=__spec__.name, runs_by_dataset=RUNS,
                            panel_history=(str(parent),),
                            additional_sources=tuple(str(parent / name) for name in ('model.pt', 'fit.json')))
        return
    rt = read(args.runtime)
    d = rt['dataset']
    if rt['run_id'] != RUNS[d]:
        raise ValueError('Unexpected frozen Practical echo ablation')
    if args.action == 'dispatch':
        dispatch(rt, args.runtime)
    else:
        anchor = fitted.expected(d)['source_anchor']
        fitted.base.predict(rt, fit_contract=fitted.expected, receivers=fitted.RECEIVERS, counts=fitted.COUNTS,
                            adapt=partial(OriginalObservationRecovery, anchor=anchor), routing=fitted.stage.ROUTING)


if __name__ == '__main__':
    main()
