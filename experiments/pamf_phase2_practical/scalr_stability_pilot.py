"""Matched MIX02, independent pool/receiver fits. Score only after all predictions."""
import argparse
import os
import subprocess
import sys

from .io import read, require, write
from . import scalr_pilot as pilot, scalr_orbit_pilot as suite

CONFIG = 'configs/pamf_phase2_scalr_stability_20261213.json'
CENTROID = 'configs/pamf_phase2_scalr_centroid_20261213.json'
DECOUPLED = 'configs/pamf_phase2_scalr_decoupled_20261213.json'
COUNTER = 'configs/pamf_phase2_scalr_counter_20261213.json'
GAIN = 'configs/pamf_phase2_scalr_gain_20261213.json'
PERSISTENCE = 'configs/pamf_phase2_scalr_persistence_20261213.json'
ACTIONS = 'configs/pamf_phase2_scalr_actions_20261213.json'
SHORTLIST = 'configs/pamf_phase2_scalr_shortlist_20261213.json'
RISK = 'configs/pamf_phase2_scalr_risk_20261213.json'
CONTINUOUS = 'configs/pamf_phase2_scalr_continuous_20261213.json'
DUAL = {1:'configs/pamf_phase2_scalr_dual_20261213.json',
        2:'configs/pamf_phase2_scalr_dual_20261213_02.json',
        3:'configs/pamf_phase2_scalr_dual_20261213_03.json'}
SHORTLIST_REPLICAS = {2:'configs/pamf_phase2_scalr_shortlist_20261213_02.json',
                      3:'configs/pamf_phase2_scalr_shortlist_20261213_03.json'}


def units(cfg):
    return [(pool, rx) for pool, receivers in cfg['pools'].items() for rx in receivers]


def local(cfg, pool):
    return dict(cfg, episode=pool+'/'+cfg['mix'], receivers=cfg['pools'][pool])


def run_worker(indices, config=CONFIG):
    import torch
    cfg, rt, root = pilot.runtime(config)
    models = pilot._freeze(cfg, rt)
    before = [a.detach().clone() for a in models[0].state_dict().values()]
    for index in indices:
        pool, rx = units(cfg)[index]
        task = local(cfg, pool)
        print('BEGIN', pool, rx, flush=True)
        suite.predict(task, rt, root/pool, rx, models)
        require(all(torch.equal(a,b) for a,b in zip(before, models[0].state_dict().values())),
                'Frozen F state changed')
        write(root/pool/rx/'worker.json', dict(status='FROZEN', rx=rx, episode=task['episode'],
              F_updates=0, G_loaded=False, G_calls=0, query_fit=False, truth_read=False,
              peak_cuda_bytes=torch.cuda.max_memory_allocated()))
        print('FROZEN', pool, rx, flush=True)


def verify(cfg, root):
    peaks = {}
    for pool,rx in units(cfg):
        where = root/pool/rx
        task = local(cfg, pool)
        worker = read(where/'worker.json')
        require(worker['status']=='FROZEN' and worker['rx']==rx and worker['episode']==task['episode'],
                'Unfinished or mismatched receiver')
        peaks[pool+'-'+rx] = worker['peak_cuda_bytes']
        path = where/'predictions'
        done = read(path/'complete.json')
        index = read(path/'predictions.json')
        expected = suite.expected(task, rx)
        require(done['status']=='PREDICTIONS_COMPLETE' and done['query_fit'] is False
                and done['truth_read'] is False and index['model_seed']==cfg['seed']
                and index['capsule']==pilot._capsule(task,rx) and done['capsule_id']==index['capsule_id']
                and len(index['rows'])==done['rows']==len(expected)
                and pilot._keys(index['rows'])==expected
                and all((path/r['prediction']).is_file() for r in index['rows']),
                'Missing or misbound predictions')
    return peaks


def launch(config=CONFIG):
    cfg, _, root = pilot.runtime(config)
    devices = os.environ['CUDA_VISIBLE_DEVICES'].split(',')
    require(3 <= len(devices) <= 6 and len(devices)==len(set(devices)), 'Expected 3-6 distinct GPUs')
    root.mkdir(exist_ok=False)
    workers = []
    command = [sys.executable, '-u', '-m', 'experiments.pamf_phase2_practical.scalr_stability_pilot']
    if config == CENTROID:
        command.append('--centroid')
    elif config == DECOUPLED:
        command.append('--decoupled')
    elif config == COUNTER:
        command.append('--counter')
    elif config == GAIN:
        command.append('--gain')
    elif config == PERSISTENCE:
        command.append('--persistence')
    elif config == ACTIONS:
        command.append('--actions')
    elif config == CONTINUOUS:
        command.append('--continuous')
    elif config in DUAL.values():
        command.extend(['--dual', str(next(k for k,v in DUAL.items() if v==config))])
    elif config == RISK:
        command.append('--risk')
    elif config == SHORTLIST:
        command.append('--shortlist')
    elif config in SHORTLIST_REPLICAS.values():
        slot = next(k for k,v in SHORTLIST_REPLICAS.items() if v==config)
        command.extend(['--shortlist-replica',str(slot)])
    for slot,gpu in enumerate(devices):
        ids = list(range(slot, len(units(cfg)), len(devices)))
        with (root / f'worker{slot}.log').open('x') as log:
            proc = subprocess.Popen(command+['predict','--indices', *map(str,ids)],
                 env=dict(os.environ, CUDA_VISIBLE_DEVICES=gpu), stdout=log, stderr=subprocess.STDOUT)
        workers.append(proc)
        print('STARTED', slot, gpu, ids, proc.pid, flush=True)
    status = [proc.wait() for proc in workers]
    require(not any(status), 'Failed workers: '+str(status))
    peaks = verify(cfg, root)
    write(root/'predictions_complete.json', dict(status='ALL_PREDICTIONS_FIXED', units=len(peaks),
           peak_cuda_bytes=peaks, F_updates=0, G_loaded=False, G_calls=0, query_fit=False, truth_read=False))
    print('ALL_PREDICTIONS_FIXED', flush=True)
    subprocess.run(command + ['score'], check=True)


def score(config=CONFIG):
    from .episodic_score import run
    cfg, rt, root = pilot.runtime(config)
    require(read(root/'predictions_complete.json')['status']=='ALL_PREDICTIONS_FIXED', 'Global closure required')
    verify(cfg, root)
    for pool,rx in units(cfg):
        where = root/pool/rx
        run(rt, dict(prediction=where/'predictions', output=where/'scores'))
        print('SCORED', pool, rx, flush=True)
    print('SCORED_COMPLETE', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['launch','predict','score'])
    parser.add_argument('--indices', nargs='+', type=int)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--centroid',action='store_true')
    mode.add_argument('--decoupled',action='store_true')
    mode.add_argument('--counter',action='store_true')
    mode.add_argument('--gain',action='store_true')
    mode.add_argument('--persistence',action='store_true')
    mode.add_argument('--actions',action='store_true')
    mode.add_argument('--shortlist',action='store_true')
    mode.add_argument('--risk',action='store_true')
    mode.add_argument('--dual',type=int,choices=tuple(DUAL))
    mode.add_argument('--continuous',action='store_true')
    mode.add_argument('--shortlist-replica',type=int,choices=tuple(SHORTLIST_REPLICAS))
    args = parser.parse_args()
    config = (SHORTLIST_REPLICAS[args.shortlist_replica] if args.shortlist_replica
              else CONTINUOUS if args.continuous else DUAL[args.dual] if args.dual
              else RISK if args.risk else SHORTLIST if args.shortlist else ACTIONS if args.actions
              else PERSISTENCE if args.persistence else GAIN if args.gain
              else COUNTER if args.counter else DECOUPLED if args.decoupled
              else CENTROID if args.centroid else CONFIG)
    if args.action == 'launch':
        launch(config)
    elif args.action == 'score':
        score(config)
    else:
        run_worker(args.indices,config)
