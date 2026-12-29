"""N607 line-owned queue. No persistent SSH, no cross-owner process control."""
import os
import subprocess
import sys
import time
from pathlib import Path

from .io import atomic, read, require, write
from .scalr_shared_run import context, verify

MODULE = 'experiments.pamf_phase2_practical.scalr_shared_run'
ORDER = (2, 3, 4, 5, 6, 7, 0, 1)


def devices():
    def rows(query):
        text = subprocess.check_output(['nvidia-smi', '--query-'+query, '--format=csv,noheader,nounits'],
                                       text=True)
        return [s.split(', ') for s in text.splitlines() if s.strip()]
    card = {int(i):(key, int(free)) for i, key, free in rows('gpu=index,uuid,memory.free')}
    apps = {(key, int(pid)):int(mib) for key, pid, mib in rows('compute-apps=gpu_uuid,pid,used_memory')}
    return card, apps


PROC = Path('/proc')


def ended_paused_job(queue, entry):
    # A suspended queue may still have real running jobs. Only a confirmed
    # defunct PID releases its future peak. The live memory reading still applies.
    pid = entry.get('pid')
    if not queue.get('paused') or not isinstance(pid, int) or pid <= 0:
        return False
    try:
        stat = (PROC/str(pid)/'stat').read_text()
    except FileNotFoundError:
        return True
    return stat.rsplit(') ',1)[-1].startswith('Z ')


def capacity(shared, gpu, own, *, own_file='SCALR.json'):
    cards, apps = devices()
    key, free = cards[gpu]
    reserve = 0
    for state in shared.glob('*.json'):
        if state.name == own_file:
            continue
        data = read(state)
        jobs = data.get('jobs', [])
        for job in jobs:
            if job.get('gpu') not in (gpu, None):
                continue
            if job.get('status') in ('READY','QUEUED','WAITING') and data.get('owner')=='OSR':
                reserve += int(job['peak_mib'])
            if job.get('status') in ('STARTING','RUNNING','RESERVED'):
                free -= max(0, int(job['peak_mib'])-apps.get((key, job.get('pid')), 0))
        if state.stem.lower().startswith('osr') and (data.get('ready') or data.get('ready_tasks')):
            reserve = max(reserve, int(data.get('peak_mib', data.get('expected_peak_mib', 8192))))
        for entry in data.get('reservations', []):
            if int(entry['gpu']) == gpu and not ended_paused_job(data, entry):
                free -= max(0, entry['peak_mib']-apps.get((key, entry.get('pid')), 0))
    for entry in own:
        if entry['gpu'] == gpu:
            free -= max(0, entry['peak_mib']-apps.get((key, entry.get('pid')), 0))
    return free-reserve


def launch(config, *, module=MODULE, verify_rows=verify, live_queue=False, native_queue=False):
    import fcntl
    cfg, rt, root = context(config)
    root.mkdir(exist_ok=False)
    shared = Path(rt['project'])/'runtime'/'phase2_gpu'
    shared.mkdir(parents=True, exist_ok=True)
    queue = shared/('SCALR-native.json' if native_queue else 'SCALR-live.json' if live_queue else 'SCALR.json')
    if queue.exists():
        old = read(queue)
        require(not old['reservations'] and not old['ready'], 'Outstanding SCALR queue')
    command = [sys.executable, '-u', '-m', module]
    live, failed, waiting = {}, [], []
    def publish():
        atomic(queue, dict(owner='SCALR', run_id=cfg['run_id'], ready=waiting,
                          reservations=[entry for _,entry in live.values()], updated=time.time()))
    for route, path in enumerate(cfg['paths']):
        peak = cfg['expected_peak_mib'][route]
        waiting = [dict(path=path, index=i, peak_mib=peak) for i in range(len(cfg['units']))]
        publish()
        # DURA is a new path. Measure one live worker before admitting another.
        measured = (route == 0 and cfg.get("solver")!="pagr_legacy") or bool(cfg.get("previous_predictions"))
        while live or waiting:
            for i, (process, entry) in list(live.items()):
                status = process.poll()
                if status is None:
                    continue
                del live[i]
                print('EXIT', path, i, process.pid, status, flush=True)
                if status:
                    failed.append(entry)
                    waiting.clear()
                if not measured:
                    measured = True
                publish()
            if failed and not live:
                raise RuntimeError('Worker failure, no scoring: '+str(failed))
            if not measured and live:
                cards, apps = devices()
                for process, entry in live.values():
                    key = cards[entry['gpu']][0]
                    log = root/(path+'-'+str(entry['index'])+'.log')
                    if (key, process.pid) in apps and 'FEATURES' in log.read_text(encoding='utf-8'):
                        measured = True
                        print('MEASURED_MIB', path, apps[key, process.pid], flush=True)
            if waiting and (measured or not live):
                cards, _ = devices()
                owned = [v for _,v in live.values()]
                candidates = sorted(ORDER, key=lambda i:(sum(e['gpu']==i for e in owned), ORDER.index(i)))
                for gpu in candidates:
                    if cards[gpu][1] < peak+cfg['reserve_mib']:
                        continue
                    with (shared/f'gpu-{gpu}.lock').open('a') as lock:
                        fcntl.flock(lock, fcntl.LOCK_EX)
                        available = capacity(shared, gpu, owned, own_file=queue.name)
                        if available < peak+cfg['reserve_mib']:
                            continue
                        job = waiting.pop(0)
                        i = job['index']
                        entry = dict(job, gpu=gpu, pid=None)
                        live[i] = (None, entry)
                        publish()
                    try:
                        with (root/f'{path}-{i}.log').open('x') as log:
                            process = subprocess.Popen(command+['predict','--config',config,'--index',str(i),
                                                       '--path',path], env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu)),
                                                       stdout=log, stderr=subprocess.STDOUT)
                    except OSError:
                        del live[i]
                        waiting.clear()
                        publish()
                        raise
                    entry['pid'] = process.pid
                    live[i] = (process, entry)
                    publish()
                    print('START', path, i, gpu, process.pid, available, flush=True)
                    break
            if live or waiting:
                time.sleep(2 if live else 15)
    verify_rows(cfg, rt, root)
    write(root/'predictions_complete.json', dict(status='ALL_PREDICTIONS_FIXED', truth_read=False))
    print('PREDICTIONS_FIXED', flush=True)
    subprocess.run(command+['score','--config',config], check=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES=''))
    print('SCORED', flush=True)
