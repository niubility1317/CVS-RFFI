"""Original research PAWR-Net V18, no component substitutions."""
import sys
import os
import time
import subprocess
from pathlib import Path
import numpy as np

from . import pawr_force as force
from . import pawr_lora24 as p
from .five_direct import TARGET,VIEWS,LIMIT,read,write,slots,RUN as DIRECT
from .full_packet_views import native, source_contract, target_contract

RUN='20261214-phase1-lora-pawr-original-s2026092702-m3-r01'
HISTORY='20261213-phase1-pawr-private-directions-lora-wisig-s2026122323-r01'
MODULE='experiments.pamf_lora_main.pawr_original'
SEED=2026092702
TASKS=force.TASKS
SHARDS=8
ARMS=('plain_original','sat_original','old_original')


def declaration(k):
    return dict(run=RUN,seed=SEED,rows=list(ARMS),pairs=[list(t) for t in TASKS[k::SHARDS]],
                parent=HISTORY,n=LIMIT,truth_read=False)


from .pawr_cross import readers


def worker(rt,shard):
    import torch
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    root=Path(rt['run_root'])
    if rt['run_id']!=RUN or root.name!=RUN or not -1<=shard<SHARDS:
        raise ValueError('Unknown job')
    if shard<0 and any('target' in k for k in rt):
        raise ValueError('No target handles during smoke')
    w,models=readers(rt)
    project=Path(rt['project'])
    a,v=p.library(project)
    if a.V18_RUN!=HISTORY:
        raise ValueError('Unexpected archived model')
    sys.modules.pop('experiments.pamf_lora_main.physical',None)
    original=a.original(v,project,'lora')
    old=v.q.dual.identity.reader(project,'lora')

    def classify(x):
        y=a.as_complex(x).cuda()
        z=torch.cat([original(t)[2] for t in y.split(16)])
        if not torch.isfinite(z).all() or z.shape!=y.shape:
            raise ValueError('Invalid V18 recovery')
        raw=w.dsp.encode(w.dsp.aperture(np.from_dlpack(z.cpu())),'full')
        logits=[f(w.tensor(w.dsp.normalize(raw,stats),'cuda:0'))[0] for f,stats in models]
        logits.append(old(z.contiguous()))
        if any(q.shape!=(len(x),10) or not torch.isfinite(q).all() for q in logits):
            raise ValueError('Invalid scores')
        return torch.stack([*[q.argmax(1) for q in logits],(z!=y).any(1).long()],1).cpu()

    with torch.no_grad():
        if shard<0:
            src=Path(rt['source_root'])
            x=native(src,'L_s',source_contract(src)['counts']['L_s'])[:6]
            proof=classify(x)
            print('SOURCE_SMOKE_PASS',proof.shape,flush=True)
            return
        cache=root.parent/DIRECT/'full_iq'
        target=Path(rt['native_target_root'])
        target_contract(target)
        if read(cache/'complete.json')!=dict(receivers=list(TARGET),views=list(VIEWS[1:]),per_rx=LIMIT,truth_read=False):
            raise ValueError('Original views absent')
        out=root/'predictions'/f'shard-{shard}'
        out.mkdir(parents=True)
        for rx,view in TASKS[shard::SHARDS]:
            x=native(target,rx,LIMIT) if view=='clean' else np.load(cache/f'{rx}-{view}.npy',mmap_mode='r',allow_pickle=False)
            if x.shape!=(LIMIT,8192) or x.dtype!=np.complex64:
                raise ValueError('Unexpected packet matrix')
            z=torch.cat([classify(x[i:i+96]) for i in range(0,LIMIT,96)])
            np.save(out/f'{rx}__{view}.npy',np.from_dlpack(z),allow_pickle=False)
            print('PREDICTED',rx,view,flush=True)
        write(out/'complete.json',declaration(shard))


def dispatch(rt,path):
    root=Path(rt['run_root'])
    if root.name!=RUN or Path.cwd()!=Path(rt['release_root']):
        raise ValueError('Wrong release')
    root.mkdir()
    (root/'logs').mkdir()
    src=root/'source.json'
    write(src,{k:v for k,v in rt.items() if k not in ('native_target_root','external_releases')})
    todo=list(range(SHARDS))
    active,done={},[]
    def launch(key,gpu):
        with (root/'logs'/f'{key}.log').open('x') as log:
            proc=subprocess.Popen([sys.executable,'-u','-m',MODULE,'worker',str(src if key==-1 else path),str(key)],
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='2',
                         OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1'),
                stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
        active[key]=(gpu,proc)
        print('START',key,gpu,proc.pid,flush=True)
    def state(status):
        write(root/'state.json',dict(status=status,completed=done,
            active={k:[g,q.pid] for k,(g,q) in active.items()}),state=True)
    state('SOURCE_SMOKE')
    while not (free:=[g for g,mb,busy in slots() if mb>=6500]):
        time.sleep(10)
    launch(-1,free[0])
    state('SOURCE_SMOKE')
    if active[-1][1].wait()!=0:
        state('FAILED')
        raise RuntimeError('Smoke failed')
    active.clear()
    while todo or active:
        for k,(g,q) in list(active.items()):
            if q.poll() is None:
                continue
            if q.returncode:
                state('FAILED')
                raise RuntimeError(k)
            done.append(k)
            del active[k]
        if todo:
            for g,mb,busy in slots():
                if todo and mb>=6500 and g not in {i for i,_ in active.values()}:
                    launch(todo.pop(0),g)
        state('RUNNING')
        if todo or active:
            time.sleep(8)
    state('PREDICTIONS_FROZEN')


if __name__=='__main__':
    action,path,*args=sys.argv[1:]
    if action=='dispatch':
        dispatch(read(path),path)
    elif action=='worker':
        worker(read(path),int(args[0]))
    else:
        raise ValueError(action)
