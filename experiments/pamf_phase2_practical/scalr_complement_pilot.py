"""Matched raw-received Phase2 matrix. One worker per receiver, global scoring barrier."""
import argparse
import os
import subprocess
import sys
from pathlib import Path

from . import scalr_orbit_pilot as suite, scalr_pilot as pilot
from .io import read, require, write

CONFIG = 'configs/pamf_phase2_scalr_complement_20261213.json'
ONESHOT = 'configs/pamf_phase2_scalr_oneshot_20261213.json'


def predict(rx, config=CONFIG):
    import torch
    from .milkr.scalr_complement import bases
    cfg, rt, root = pilot.runtime(config)
    require(rx in cfg['receivers'], 'Unregistered receiver')
    models = pilot._freeze(cfg, rt)
    before = [v.clone() for v in models[0].state_dict().values()]
    ranks = ([[ (len(m),u.shape[1],v.shape[1]) for m,u,v in group] for group in bases(models[1])]
             if config == CONFIG else [])
    print('FROZEN_SPANS', rx, ranks, flush=True)
    suite.predict(cfg, rt, root, rx, models)
    require(all(torch.equal(a,b) for a,b in zip(before, models[0].state_dict().values())),
            'Frozen F state changed')
    write(root / rx / 'worker.json', dict(status='FROZEN', rx=rx, F_updates=0, G_loaded=False,
          G_calls=0, query_fit=False, truth_read=False, ranks=ranks,
          peak_cuda_bytes=torch.cuda.max_memory_allocated()))


def launch(config=CONFIG):
    cfg, rt, root = pilot.runtime(config)
    devices = os.environ['CUDA_VISIBLE_DEVICES'].split(',')
    require(len(devices) == len(set(devices)) == len(cfg['receivers']), 'One GPU per receiver')
    root.mkdir(exist_ok=False)
    workers = []
    command = [sys.executable, '-u', '-m', 'experiments.pamf_phase2_practical.scalr_complement_pilot']
    if config == ONESHOT:
        command.append('--oneshot')
    for rx, gpu in zip(cfg['receivers'], devices):
        with (root / (rx + '.log')).open('x') as log:
            child = subprocess.Popen(command + ['predict', '--rx', rx],
                    env=dict(os.environ, CUDA_VISIBLE_DEVICES=gpu), stdout=log, stderr=subprocess.STDOUT)
        print('STARTED', rx, gpu, child.pid, flush=True)
        workers.append((rx, child))
    statuses = {rx: proc.wait() for rx,proc in workers}
    require(not any(statuses.values()), 'Worker failed: '+str(statuses))
    peaks = {}
    for rx in cfg['receivers']:
        state = read(root / rx / 'worker.json')
        require(state['status']=='FROZEN' and state['rx']==rx, 'Missing worker closure')
        peaks[rx] = state['peak_cuda_bytes']
    write(root/'predictions_complete.json', dict(status='ALL_PREDICTIONS_FIXED',
          receivers=list(cfg['receivers']), peak_cuda_bytes=peaks,
          F_updates=0, G_loaded=False, G_calls=0, query_fit=False, truth_read=False))
    print('ALL_PREDICTIONS_FIXED', flush=True)
    subprocess.run(command + ['score'], check=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['predict','score','launch'])
    parser.add_argument('--rx')
    parser.add_argument('--oneshot', action='store_true')
    args = parser.parse_args()
    config = ONESHOT if args.oneshot else CONFIG
    if args.action == 'predict':
        predict(args.rx, config)
    elif args.action == 'score':
        pilot.score(config, matrix=suite.expected)
    else:
        launch(config)
