"""One frozen LoRa PAWR V18 forward, three always-on waveforms and a shared frozen reader."""
from pathlib import Path
import os
import subprocess
import sys
import time

import numpy as np
from . import pawr_lora24 as p
from .five_direct import read, write, TARGET, VIEWS, LIMIT, slots, RUN as DIRECT

RUN = '20261214-phase1-lora-pawr18-force-s2026092702-m3-r01'
MODULE = 'experiments.pamf_lora_main.pawr_force'
SEED = 2026092702
ARMS = ('dura','gain','forced')
TASKS = [(rx,view) for rx in TARGET for view in VIEWS]
SHARDS = 8


def check_front(meta):
    if meta != dict(run=p.RUN,waveform_run=p.PARENT,teacher_run=p.SAT,teacher=SEED,teacher_epoch=112,
                    fit=960,draws=4,folds=4,readout='marginal',target_reads=0,U_truth_reads=0):
        raise ValueError('Expected the source-frozen E112-guided LoRa front')


def declaration(shard):
    return dict(run=RUN,front=p.RUN,seed=SEED,reader=p.SAT,arms=list(ARMS),shard=shard,
                pairs=[list(k) for k in TASKS[shard::SHARDS]],n=LIMIT,truth_read=False)


def inference(a,v,net,nets,params,route,y):
    import torch
    state=net(y)
    data=a.pack(state)
    scores=v.d.r.estimate(route,a.cues(state),False)
    means=scores.mean(-1)
    choice=means.argmax(1)
    ref=v.u.at(data['pair'],choice)
    updates=[v.role_updates(data,k,nets,params) for k in range(2)]
    parts=v.d.select_role(tuple(t[0][:,2] for t in updates),choice)
    corrected=ref+parts.sum(2).flatten(-2)
    # Same marginal directions, signs, normalization and dose. Omit only the final raw bypass.
    return torch.stack((state[:,2],state[:,4],corrected)),means


def worker(rt,shard):
    import torch
    from .full_packet_views import native, target_contract, source_contract
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    root=Path(rt['run_root'])
    folder=root.parent/p.RUN/'front'
    check_front(read(folder/'frozen.json'))
    if rt['run_id']!=RUN or root.name!=RUN or not -1<=shard<SHARDS:
        raise ValueError('Unexpected source or prediction worker')
    if shard==-1 and any('target' in k or 'query' in k for k in rt):
        raise ValueError('No target handles for source check')
    infer,batch=p.classifier(rt,'sat',SEED)
    a,v=p.library(Path(rt['project']))
    net,nets=p.restore_modules(v,folder)
    d=torch.load(folder/'decisions.pt',map_location='cpu',weights_only=True)
    params=v.c.deploy(d['params'],'cuda')
    route=[tuple(w.cuda() for w in group) for group in d['route']]
    with torch.no_grad():
        if shard==-1:
            src=Path(rt['source_root'])
            y=a.as_complex(native(src,'L_s',source_contract(src)['counts']['L_s'])[:8]).cuda()
            obs,info=a.infer(v,net,nets,params,route,y)
            z,means=inference(a,v,net,nets,params,route,y)
            for x,expected in zip(z[:2],obs[1:3],strict=True):
                torch.testing.assert_close(x,expected)
            torch.testing.assert_close(torch.where((means.max(1).values>0)[:,None],z[2],y),obs[4])
            for x in z:
                if infer(np.from_dlpack(x.cpu()),'clean').shape!=(len(y),):
                    raise ValueError('Unexpected logits')
            print('SOURCE_SMOKE_PASS', [q[-1].tolist() for q in route],flush=True)
            return
        target=Path(rt['native_target_root'])
        target_contract(target)
        cache=root.parent/DIRECT/'full_iq'
        if read(cache/'complete.json')!=dict(receivers=list(TARGET),views=list(VIEWS[1:]),
                                              per_rx=LIMIT,truth_read=False):
            raise ValueError('Original direct IQ incomplete')
        out=root/'predictions'/f'shard-{shard}'
        out.mkdir(parents=True)
        for rx,view in TASKS[shard::SHARDS]:
            x=native(target,rx,LIMIT) if view=='clean' else np.load(cache/f'{rx}-{view}.npy',
                                                             mmap_mode='r',allow_pickle=False)
            if x.shape!=(LIMIT,8192) or x.dtype!=np.complex64:
                raise ValueError('Expected full packet')
            result=[]
            for start in range(0,LIMIT,batch):
                chunk=x[start:start+batch]
                z,means=zip(*(inference(a,v,net,nets,params,route,a.as_complex(chunk[j:j+16]).cuda())
                              for j in range(0,len(chunk),16)))
                waves=torch.cat(z,1).cpu()
                if not torch.isfinite(waves).all():
                    raise ValueError('Nonfinite restored packet')
                labels=torch.stack([infer(np.from_dlpack(t),view) for t in waves],1)
                result.append(torch.cat((labels.float(),torch.cat(means)),1).cpu())
            row=np.from_dlpack(torch.cat(result))
            if row.shape!=(LIMIT,5) or not np.isfinite(row).all():
                raise ValueError('Incomplete prediction block')
            np.save(out/f'{rx}__{view}.npy',row,allow_pickle=False)
            print('PREDICTED',rx,view,len(row),flush=True)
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
