"""Source-only task-guided real gain and post-correction packet selection."""
import os
import subprocess
import sys
import time
import types
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

from . import pawr_cross as cross, pawr_lora24 as p, pawr_force as force
from .five_direct import read, write, slots, VIEWS, TARGET, LIMIT, RUN as DIRECT
from .full_packet_views import native,source_contract,target_contract

RUN='20261214-phase1-lora-pawr-refit-s2026092702-m2-r01'
MODULE='experiments.pamf_lora_main.pawr_refit'
SEED=2026092702
TRAIN_SEED=2026121477
STEPS=5000
BATCH=16
SHARDS=8
TASKS=force.TASKS
ARMS=('plain_task','plain_select','sat_task','sat_select')
MIX='20261125-phase1-lora-dura-w24-train-s2026112991-r01-release'


def declaration(k):
    return dict(run=RUN,seed=SEED,rows=list(ARMS),pairs=[list(t) for t in TASKS[k::SHARDS]],
                parent=p.RUN,steps=STEPS,n=LIMIT,truth_read=False)


def projector(w,stats):
    """Differentiable 48/125 polyphase and full W24 detail readout. For source training only."""
    from scipy.signal import resample_poly
    from .clean_aperture import padded_crop,native_edge_positions
    taps=resample_poly(np.eye(1250,dtype=np.float32),48,125,axis=1)[:,48:432]
    matrix=w.tensor(np.ascontiguousarray(taps),'cuda:0')
    crop=w.tensor(padded_crop(tuple(range(8))).astype(np.int64),'cuda:0')
    edges=w.tensor((np.arange(8)[:,None]*1024+np.asarray(native_edge_positions(24))).astype(np.int64),'cuda:0')
    grid=torch.tensor(w.dsp.TIME.tolist(),device='cuda',dtype=torch.float64)
    inv=torch.tensor(w.dsp.INVERSE.tolist(),device='cuda',dtype=torch.complex128)
    median,scale=stats
    center=w.tensor(median,'cuda:0')
    den=w.tensor(np.maximum(scale,np.median(scale,axis=-1,keepdims=True)),'cuda:0')
    def project(z):
        x=z[:,crop]
        c=torch.complex(x.real.contiguous()@matrix,x.imag.contiguous()@matrix)
        x=torch.cat((c,z[:,edges]),-1)*inv
        mid=x[:,:,:384]
        k=((torch.fft.fft(mid).abs().argmax(-1)+192)%384-192).double()*1000
        delta=(mid[:,:,36:]*mid[:,:,:-36].conj()).mean(-1)
        lag=36/384000
        hz=k+torch.angle(delta*torch.exp(-2j*torch.pi*k*lag))/(2*torch.pi*lag)
        a=x*torch.exp(-2j*torch.pi*hz[:,:,None]*grid)
        r=a/a[:,:,:384].mean(-1,keepdim=True)-1
        first,mean=r[:,0],r[:,1:7].mean(1)
        parts=[torch.cat((b[:,384:408],b[:,i:i+208],b[:,408:]),1)
               for b in (first,mean,first-mean) for i in (0,176)]
        iq=torch.view_as_real(torch.stack(parts,1)).transpose(-1,-2).float()
        b=torch.asinh((iq-center)/den)
        return b/b.square().sum(2,keepdim=True).mean(-1,keepdim=True).clamp_min(1e-12).sqrt()
    return project


def mixture(project):
    import experiments
    archive=project/'releases'/MIX
    mod=types.ModuleType('lora_wide_dura_archive')
    mod.__path__=[str(archive/'experiments/pamf_lora_main')]
    sys.modules[mod.__name__]=mod
    experiments.__path__.insert(0,str(archive/'experiments'))
    from lora_wide_dura_archive.posterior_transport import condition_waveforms
    from experiments.pamf_lora_main.w24_strong_source import StrongSourceMix
    return StrongSourceMix(condition_waveforms,torch.Generator(device='cuda').manual_seed(TRAIN_SEED+1),
                           'cuda',enabled=True)


def load(rt,train):
    project=Path(rt['project'])
    folder=Path(rt['run_root']).parent/p.RUN/'front'
    force.check_front(read(folder/'frozen.json'))
    w,models=cross.readers(rt)
    project_iq=projector(w,models[1][1]) if train else None
    a,v=p.library(project)
    net,nets=p.restore_modules(v,folder)
    d=torch.load(folder/'decisions.pt',map_location='cpu',weights_only=True)
    params=v.c.deploy(d['params'],'cuda')
    route=[tuple(w.cuda() for w in group) for group in d['route']]
    from copy import deepcopy
    new=deepcopy(net.gain)
    def gain(y):
        return v.q.dual.lora_gain(new,y)[1]
    def options(y):
        obs,_=force.inference(a,v,net,nets,params,route,y)
        z=gain(y)
        # Always score the full output after direction/dose correction, not its proxy.
        return torch.stack((y,z,(z+y)*.5,obs[2],obs[0]),1)
    return w,models,project_iq,a,new,gain,options


def cues(a,t):
    # The five candidates are all packet-local. No classifier is used in routing.
    return a.cues(t)


def fit_gate(a,v,values,gains):
    x,y=torch.cat(values),torch.cat(gains)
    if not torch.isfinite(x).all() or not torch.isfinite(y).all():
        raise ValueError('Nonfinite source features')
    # Four source-only fits by packet, four observations (including clean) per packet.
    groups=torch.arange(2400).repeat(4)%4
    route=[]
    for f in range(4):
        take=groups!=f
        xx=x[take].double()
        yy=y[take].double()
        mu=xx.mean(0)
        sd=xx.std(0).clamp_min(.0001)
        design=((xx-mu)/sd).clamp(-4.,4.)
        offset=yy.mean(0)
        gram=design.T@design+.04*len(xx)*torch.eye(xx.shape[1],dtype=torch.float64)
        beta=torch.linalg.solve(gram,design.T@(yy-offset))
        route.append(tuple(t.float() for t in (mu,sd,beta,offset)))
    return route


def select(a,t,route):
    x=cues(a,t)
    q=torch.stack([((x-mu)/sd).clamp(-4.,4.)@beta+offset for mu,sd,beta,offset in route]).mean(0)
    if not torch.isfinite(q).all():
        raise ValueError('Invalid expected gains')
    idx=F.pad(q,(1,0)).argmax(1)
    return t[torch.arange(len(t),device=t.device),idx],idx


def source(rt,smoke):
    if any(k in rt for k in ('native_target_root','external_releases','query')):
        raise ValueError('Target handles forbidden')
    torch.manual_seed(TRAIN_SEED)
    w,models,project,a,new,gain,options=load(rt,True)
    teacher,stats=models[1]
    src=Path(rt['source_root'])
    data=native(src,'U_s',source_contract(src)['counts']['U_s'])
    if data.shape!=(25200,8192):
        raise ValueError('Unregistered source role')
    rng=np.random.default_rng(TRAIN_SEED)
    order=rng.permutation(len(data))
    train,gate=order[:22800],order[22800:]
    gen=torch.Generator(device='cuda').manual_seed(TRAIN_SEED)
    noise=mixture(Path(rt['project']))
    def paired(ix):
        x=a.as_complex(data[ix]).cuda()
        return x/a.rms(x)
    def noisy(x):
        return noise(x.unflatten(-1,(8,1024)),gen).flatten(-2)
    new.core.requires_grad_(True).train()
    opt=torch.optim.AdamW(new.core.parameters(),lr=1.2e-4,weight_decay=.0001)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=1e-5)
    root=Path(rt['run_root'])/'adapt'
    if not smoke:
        root.mkdir()
    seen=accepted=0
    start=time.monotonic()
    for step in range(1,2 if smoke else STEPS+1):
        x=paired(rng.choice(train,BATCH,replace=False))
        y=noisy(x)
        with torch.no_grad():
            if smoke:
                ref=w.dsp.aperture(np.from_dlpack(x.cpu()))
                exact=w.tensor(w.dsp.normalize(w.dsp.encode(ref,'full'),stats),'cuda:0')
                err=(exact-project(x)).abs()
                print('PREPROCESS',float(err.mean()),float(err.max()),flush=True)
                if not torch.isfinite(err).all() or err.mean()>.002:
                    raise ValueError('Source projection mismatch')
            clean=project(x)
            logits,feat=teacher(clean)
            prob=logits.softmax(1)
            conf,pseudo=prob.max(1)
            valid=conf>=.95
            seen+=len(x)
            accepted+=int(valid.sum())
        opt.zero_grad(set_to_none=True)
        z=gain(torch.cat((y,x[:4])))
        enc=project(z)
        pred,h=teacher(enc)
        ce=(F.cross_entropy(pred[:BATCH],pseudo,reduction='none')*valid).mean()
        geom=(1-F.cosine_similarity(h[:BATCH],feat)).mean()
        fidelity=F.smooth_l1_loss(enc[:BATCH],clean)
        keep=F.kl_div(pred[BATCH:].log_softmax(1),prob[:4],reduction='batchmean')
        preserve=(z[BATCH:]-x[:4]).abs().square().mean()
        wav=(z[:BATCH]-x).abs().square().mean()
        loss=ce+.75*geom+.25*fidelity+.5*keep+2*preserve+.15*wav
        loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(new.core.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        sched.step()
        if step==1 or step%250==0:
            print('FIT',step,float(loss.detach()),float(ce.detach()),float(geom.detach()),
                  float(grad),accepted,seen,round(time.monotonic()-start,1),flush=True)
    if smoke:
        if not grad>0:
            raise ValueError('No task gradient')
        print('SOURCE_SMOKE_PASS',flush=True)
        return
    new.eval().requires_grad_(False)
    torch.save(new.state_dict(),root/'gain.pt')
    xs,ys=[],[]
    with torch.no_grad():
        for draw in range(4):
            for idx in np.split(gate,150):
                x=paired(idx)
                t=options(x if draw==0 else noisy(x))
                pseudo=teacher(project(x))[0].argmax(1)
                q=teacher(project(t.flatten(0,1)))[0].reshape(len(x),5,10)
                hit=q.argmax(2)==pseudo[:,None]
                slot=pseudo[:,None,None].expand(-1,5,1)
                m=q.gather(2,slot).squeeze(-1)-q.scatter(2,slot,-torch.inf).amax(-1)
                score=.55*m/(2+m.abs())+.45*hit.float()
                xs.append(cues(a,t).cpu())
                ys.append((score[:,1:]-score[:,:1]).cpu())
            print('DECISION_DRAW',draw,flush=True)
    route=fit_gate(a,None,xs,ys)
    torch.save(route,root/'select.pt')
    write(root/'frozen.json',dict(run=RUN,seed=TRAIN_SEED,parent=p.RUN,steps=STEPS,seen=seen,accepted=accepted,
               gate_packets=2400,teacher=p.SAT,teacher_seed=SEED,truth_reads=0,target_reads=0,
               seconds=time.monotonic()-start,peak_bytes=torch.cuda.max_memory_allocated()))
    print('SOURCE_FROZEN',flush=True)


def worker(rt,shard):
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    root=Path(rt['run_root'])
    if rt['run_id']!=RUN or root.name!=RUN or not -2<=shard<SHARDS:
        raise ValueError('Unregistered job')
    if shard<0:
        return source(rt,shard==-1)
    folder=root/'adapt'
    info=read(folder/'frozen.json')
    if (info['run']!=RUN or info['steps']!=STEPS or info['teacher_seed']!=SEED or info['parent']!=p.RUN
            or info['truth_reads'] or info['target_reads']):
        raise ValueError('Not the frozen source model')
    w,models,_,a,new,gain,options=load(rt,False)
    new.load_state_dict(torch.load(folder/'gain.pt',weights_only=True,map_location='cpu'))
    new.eval().requires_grad_(False)
    route=[tuple(q.cuda() for q in rec) for rec in torch.load(folder/'select.pt',weights_only=True,map_location='cpu')]
    cache=root.parent/DIRECT/'full_iq'
    target=Path(rt['native_target_root'])
    target_contract(target)
    if read(cache/'complete.json')!=dict(receivers=list(TARGET),views=list(VIEWS[1:]),per_rx=LIMIT,truth_read=False):
        raise ValueError('Missing direct cache')
    out=root/'predictions'/f'shard-{shard}'
    out.mkdir(parents=True)
    with torch.no_grad():
        for rx,view in TASKS[shard::SHARDS]:
            x=native(target,rx,LIMIT) if view=='clean' else np.load(cache/f'{rx}-{view}.npy',mmap_mode='r',allow_pickle=False)
            if x.shape!=(LIMIT,8192) or x.dtype!=np.complex64:
                raise ValueError('Invalid IQ')
            rows=[]
            for i in range(0,LIMIT,128):
                waves,choices=[],[]
                for j in range(i,min(i+128,LIMIT),16):
                    t=options(a.as_complex(x[j:j+16]).cuda())
                    output,idx=select(a,t,route)
                    waves.append(torch.stack((t[:,1],output),1))
                    choices.append(idx)
                z=torch.cat(waves)
                enc=w.dsp.encode(w.dsp.aperture(np.from_dlpack(z.flatten(0,1).cpu())),'full')
                labels=[]
                for model,stats in models:
                    q=model(w.tensor(w.dsp.normalize(enc,stats),'cuda:0'))[0]
                    if not torch.isfinite(q).all() or q.shape!=(2*len(z),10):
                        raise ValueError('Invalid prediction')
                    labels.append(q.argmax(1).reshape(-1,2))
                rows.append(torch.cat([*labels,torch.cat(choices)[:,None]],1).cpu())
            np.save(out/f'{rx}__{view}.npy',np.from_dlpack(torch.cat(rows)),allow_pickle=False)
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
            proc=subprocess.Popen([sys.executable,'-u','-m',MODULE,'worker',str(src if key<0 else path),str(key)],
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
    while not (free:=[g for g,mb,busy in slots() if mb>=8500]):
        time.sleep(10)
    launch(-2,free[0])
    state('TRAINING')
    if active[-2][1].wait()!=0:
        state('FAILED')
        raise RuntimeError('Training failed')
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
