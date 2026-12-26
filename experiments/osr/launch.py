"""N607: one OSR owner. Measure raw first, then run matched dual restoration."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from experiments.pamf_phase2_practical.io import read, write, atomic, require

PROJECT = Path.cwd().parents[1]
SHARED = PROJECT/'runtime/phase2_gpu'
QUEUE = SHARED/'OSR.json'
CFG = read('configs/osr_r01.json')
RUN = CFG['run_id']
ROOT = PROJECT/'runs'/RUN
PEAK = 6144  # R42 precedent; one pilot, conservative even for 64 IQ.
MARGIN = 3072


def devices():
    def smi(query):
        result = subprocess.check_output(['nvidia-smi','--query-'+query,'--format=csv,noheader,nounits'],text=True)
        return [line.split(', ') for line in result.splitlines()]
    cards = {int(i):(uid,int(free)) for i,uid,free in smi('gpu=index,uuid,memory.free')}
    apps = {(uid,int(pid)):int(mem) for uid,pid,mem in smi('compute-apps=gpu_uuid,pid,used_memory')}
    return cards,apps


def status(path,phase,**fields):
    atomic(QUEUE,dict(owner='OSR',run_id=RUN,updated=time.time(),controller=os.getpid(),
        jobs=[dict(row_id=path,status=phase,peak_mib=PEAK,**fields)] if path else [],status=phase))


def claim(path,preferred):
    status(path,'READY')
    while True:
        cards,_ = devices()
        order = [preferred,1-preferred]+sorted(range(2,8),key=lambda i:-cards[i][1])
        for gpu in order:
            if cards[gpu][1] < PEAK+MARGIN:
                continue
            with (SHARED/f'gpu-{gpu}.lock').open('a') as guard:
                fcntl.flock(guard,fcntl.LOCK_EX)
                cards,apps = devices()
                uid,free = cards[gpu]
                pending = 0
                for f in SHARED.glob('*.json'):
                    if f==QUEUE:
                        continue
                    record = read(f)
                    for job in record.get('jobs',record.get('reservations',[])):
                        if job.get('gpu')==gpu and job.get('status','RUNNING') in ('STARTING','RESERVED','RUNNING'):
                            pending += max(0,job['peak_mib']-apps.get((uid,job.get('pid')),0))
                if free-pending >= PEAK+MARGIN:
                    status(path,'RESERVED',gpu=gpu,free_mib=free,pending_mib=pending,uuid=uid)
                    print('RESERVED',path,gpu,free,pending,apps,flush=True)
                    return gpu,uid
        time.sleep(15)


def worker(path,preferred):
    gpu,uid = claim(path,preferred)
    p = None
    try:
        env = dict(os.environ,CUDA_VISIBLE_DEVICES=uid,CUDA_DEVICE_ORDER='PCI_BUS_ID')
        p = subprocess.Popen([sys.executable,'-u','-m','experiments.osr.predict',path],env=env)
        status(path,'RUNNING',gpu=gpu,pid=p.pid,uuid=uid)
        print('START',p.pid,path,gpu,flush=True)
        seen = False
        while p.poll() is None:
            if not seen:
                cards,apps = devices()
                if (uid,p.pid) in apps:
                    proc = Path('/proc')/str(p.pid)
                    print('LIVE',json.dumps(dict(pid=p.pid,ppid=os.getpid(),cwd=str((proc/'cwd').resolve()),
                        args=(proc/'cmdline').read_bytes().decode().split(chr(0)),gpu=gpu,uuid=uid,
                        mib=apps[uid,p.pid],log_bytes=(ROOT/'run.log').stat().st_size)),flush=True)
                    seen = True
            time.sleep(1)
        require(p.returncode==0 and (ROOT/path/'complete.json').exists(),'Prediction failed '+path)
    finally:
        if p is not None and p.poll() is None:
            p.wait()
        status(None,'IDLE')


def main():
    require(Path.cwd().name==RUN+'-release' and ROOT.is_dir(),'Wrong release or run root')
    SHARED.mkdir(parents=True,exist_ok=True)
    if QUEUE.exists():
        require(read(QUEUE)['status']=='IDLE','Reconcile existing OSR queue first')
    write(ROOT/'started.json',dict(pid=os.getpid(),cwd=str(Path.cwd()),run_id=RUN))
    print('BEGIN',RUN,os.getpid(),flush=True)
    subprocess.run([sys.executable,'-u','-m','experiments.osr.build'],check=True)
    for i,path in enumerate(CFG['paths']):
        worker(path,i)
    subprocess.run([sys.executable,'-u','-m','experiments.osr.score'],check=True)


if __name__=='__main__':
    main()
