"""Paired LoRa reader, initialization and time-origin diagnosis. Frozen inference only."""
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

RUN='20261214-phase1-lora-pawr-cross-s2026092702-m9-r02'
HISTORY='20261128-phase1-lora-raw8192-frequency-quadrature-s2026113037-r01'
MODULE='experiments.pamf_lora_main.pawr_cross'
SEED=2026092702
TASKS=force.TASKS
SHARDS=8
ARMS=('plain_dura','plain_gain','plain_forced','plain_native','plain_history',
      'sat_native','sat_history','old_gain','old_history')


def declaration(k):
    return dict(run=RUN,seed=SEED,rows=list(ARMS),pairs=[list(t) for t in TASKS[k::SHARDS]],
                parent=p.RUN,historical=HISTORY,n=LIMIT,truth_read=False)


def readers(rt):
    # Both share the exact same full_lr_strong DSP. Each keeps its own frozen calibration and weights.
    import torch
    from . import pamf18_six, pamf18_sat
    w=pamf18_sat.setup(rt)
    refs=p.prior(rt,p.PAM)
    sat=p.prior(rt,p.SAT)
    ref=refs['refs'][str(SEED)]
    if not (refs['reader_release']==sat['reader_release']==rt['reader_release'] and
            refs['source_root']==sat['source_root']==rt['source_root'] and
            ref['backbone_seed']==w.BACKBONE_SEEDS[SEED]):
        raise ValueError('Mismatch in frozen reader or source')
    result=[]
    for run,name,module in [(ref['run_id'],ref['method'],pamf18_six),(p.SAT,f'pamf-{SEED}',pamf18_sat)]:
        folder=Path(rt['run_root']).parent/run/'F'/name
        meta=read(folder/'complete.json')
        module.validate(meta,SEED,name)
        if meta['frozen']['epoch']!=(108 if module==pamf18_six else 112):
            raise ValueError('Wrong frozen epoch')
        f=w.Reader('cuda:0',seed=SEED)
        f.load_state_dict(torch.load(folder/'best.pt',map_location='cpu',weights_only=True))
        with np.load(folder/'normalization.npz') as d:
            result.append((f.eval().requires_grad_(False),(d['median'],d['scale'])))
    return w,result


def historical(v,project,net,source):
    from copy import deepcopy
    from experiments.pamf_lora_main import w24_native_training as native_train
    root=project/'runs'/HISTORY
    mode='frequency_inphase_native'
    cfg=read(root/mode/'fit-inputs.json')
    if Path(cfg['source_root'])!=Path(source):
        raise ValueError('Wrong training split')
    branch=deepcopy(net.gain)
    native_train.load_stage(root,mode,source_contract(Path(source)),branch.core,'cuda:0')
    # E104 needs its archived ChirpResponse(samples=...), not the replay package variant.
    sys.modules.pop("experiments.pamf_lora_main.physical",None)
    previous=v.q.dual.identity.reader(project,'lora')
    return branch.eval().requires_grad_(False),previous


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
    folder=root.parent/p.RUN/'front'
    force.check_front(read(folder/'frozen.json'))
    w,models=readers(rt)
    project=Path(rt['project'])
    a,v=p.library(project)
    net,nets=p.restore_modules(v,folder)
    d=torch.load(folder/'decisions.pt',map_location='cpu',weights_only=True)
    params=v.c.deploy(d['params'],'cuda')
    route=[tuple(w.cuda() for w in group) for group in d['route']]
    history,old=historical(v,project,net,rt['source_root'])

    def classify(x):
        def recover(y):
            obs,means=force.inference(a,v,net,nets,params,route,y)
            lag=net.timer.predict(y)
            fresh=v.q.dual.lora_gain(net.gain,y)[1]
            frozen=v.q.dual.lora_gain(history,y)[1]
            return torch.cat((obs,fresh[None],frozen[None])),lag,means.max(1).values
        zs,lags,high=zip(*(recover(a.as_complex(x[i:i+16]).cuda()) for i in range(0,len(x),16)))
        waves=torch.cat(zs,1)
        if not torch.isfinite(waves).all():
            raise ValueError('Nonfinite waveforms')
        def labels(q):
            if q.shape!=(len(x),10) or not torch.isfinite(q).all():
                raise ValueError('Bad logits')
            return q.argmax(1)
        plain,sat=[],[]
        for k,t in enumerate(waves):
            packet=np.from_dlpack(t.contiguous().cpu())
            raw=w.dsp.encode(w.dsp.aperture(packet),'full')
            for j,(f,stats) in enumerate(models):
                if j==0 or k>=3:
                    (plain if j==0 else sat).append(labels(f(w.tensor(w.dsp.normalize(raw,stats),'cuda:0'))[0]))
        older=[labels(old(waves[k].contiguous())) for k in (1,4)]
        return torch.stack([*plain,*sat,*older,torch.cat(lags),torch.cat(high)],1).cpu()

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
