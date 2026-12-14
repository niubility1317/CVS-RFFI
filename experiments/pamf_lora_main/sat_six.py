"""FP32 LoRa RIEI-E and IB-RFF. One independent training trajectory per intervention."""
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from . import riei_fp32 as E, ra_author_w24sat as aug
from .five_direct import slots, read, write, TARGET, VIEWS, LIMIT, RUN as PREVIOUS
from .riei_fp32 import (base, native, models, adapter, balanced, SEED, cache, ids, iq,
                        entropy_from_logits, mutual_independence_loss)
RUN = '20261214-phase1-lora-riei-ibrff-sat-s2026092702-m6-r01'
MODULE = 'experiments.pamf_lora_main.sat_six'
ARMS = ('R1','I1','R2','R3','I2','I3')
IB = read(Path(__file__).with_name('five_recipes.json'))['ibrff']


def recipe(arm):
    if arm not in ARMS:
        raise ValueError('Unknown intervention')
    return dict(method='riei' if arm.startswith('R') else 'ibrff',
                satellite_ce=1. if arm.endswith('1') else .5,
                draws=2 if arm.endswith('1') else 8,paired=arm.endswith('3'))


def source(c):
    base.validate_train_config(c)
    if c['seed']!=SEED or c['run_id']!=RUN or any(
            c[k]!=IB['training'][k] for k in ('source_root','satellite_root')):
        raise ValueError('Unexpected split or seed')
    return native.common._source(c)


def build_cache(c):
    data,sat = source(c)
    root = Path(c['run_root'])
    n = len(data['L_s'][0])
    if n!=2800 or tuple(aug.PRACTICAL)!=tuple(VIEWS[1:]):
        raise ValueError('Changed L_s or scenes')
    output = np.lib.format.open_memmap(root/'extra.npy',mode='w+',dtype=np.complex64,shape=(6,n,8192))
    with ProcessPoolExecutor(max_workers=12,initializer=aug._init_worker,
            initargs=(c['source_root'],c['channel_code'])) as pool:
        for draw in range(2,8):
            tasks=((draw,i,int(slot)) for i,slot in enumerate(aug.scene_slots(n,draw)))
            for i,y in enumerate(pool.map(aug._augment,tasks,chunksize=12)):
                output[draw-2,i]=y
                if (i+1)%700==0:
                    print('SOURCE_DRAW',draw,i+1,flush=True)
    output.flush()
    write(root/'extra.json',dict(status='READY',role='L_s',seed=aug.AUG_SEED,draws=6),state=True)


def init(arm):
    E.configure()
    if native.common.THRESHOLD!=.95:
        raise ValueError('PL threshold must be .95')
    if arm.startswith('R'):
        return E.build(),None
    from .five_direct import configure
    configure(IB['training'])
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    return models.build('ibrff',IB['training']).cuda(),native.common._native_tools('ibrff',IB['training'])


def independence(model,z):
    out=model(z)
    mi=mutual_independence_loss(out['z_e'],out['z_r'],mode='cosine_abs',reduction='mean')
    entropy=entropy_from_logits(out['cross_emitter_logits'])+entropy_from_logits(out['cross_receiver_logits'])
    return mi,entropy


def update(model,tool,opts,x,s,y,r,u,stage,epoch,config):
    opt,enc=opts
    model.train()
    opt.zero_grad(set_to_none=True)
    method=config['method']
    paired=config['paired']
    if enc is not None:
        enc.zero_grad(set_to_none=True)
        out=model(x)
        loss=F.cross_entropy(out['emitter_logits'],y)+F.cross_entropy(out['receiver_logits'],r)
        logits=E.identity(model,s)
    else:
        tokens,q=model(x)
        loss=F.cross_entropy(q,y)
        if stage==2:
            loss=loss+(.02 if paired else .04)*tool(tokens.flatten(1),x.flatten(1))
        st,logits=model(s)
        if stage==2 and paired:
            loss=loss+.02*tool(st.flatten(1),s.flatten(1))
    sat=config['satellite_ce']*F.cross_entropy(logits,y,label_smoothing=.01)
    pl,n=native.common._pseudo(model,method,u) if u is not None else (loss.new_zeros(()),0)
    total=loss+sat+pl
    if not torch.isfinite(total):
        raise FloatingPointError('Nonfinite objective')
    total.backward()
    opt.step()
    extra=0.
    if enc is not None:
        enc.step()
        if epoch>30:
            heads=tuple(model.ec.parameters())+tuple(model.rc.parameters())
            for p in heads:
                p.requires_grad_(False)
            try:
                enc.zero_grad(set_to_none=True)
                scale=.6 if paired else 1.2
                for z in ((x,s) if paired else (x,)):
                    mi,entropy=independence(model,z)
                    penalty=scale*mi-scale*entropy
                    if not torch.isfinite(penalty):
                        raise FloatingPointError('Nonfinite disentanglement')
                    penalty.backward()
                    extra=extra+penalty.detach()
                enc.step()
            finally:
                for p in heads:
                    p.requires_grad_(True)
    return total.detach()+extra,n


def identity(model,iq):
    return E.identity(model,iq) if hasattr(model,'fed') else model(iq)[1]


@torch.no_grad()
def validate(model,x,y):
    model.eval()
    q=torch.cat([identity(model,a) for a in x.split(32)])
    if q.shape!=(len(y),10) or not torch.isfinite(q).all():
        raise ValueError('Invalid source scores')
    ce=[F.cross_entropy(a,b,reduction='sum') for a,b in zip(q.split(32),y.split(32),strict=True)]
    correct=int((q.argmax(1)==y).sum())
    return dict(n=len(y),correct=correct,accuracy=correct/len(y),nll=sum(torch.stack(ce).tolist())/len(y))


def smoke(c):
    data,sat=source(c)
    x,y,r=data['L_s']
    for arm,ref in [('R3',E.RECIPE),('I3',IB)]:
        model,tool=init(arm)
        path=Path(ref['checkpoint'])
        state=base._load(path,'cpu')
        cfg=read(path.parent/'resolved_config.json')
        if (cfg['source_root']!=c['source_root'] or cfg['code_commit']!=ref['commit']
                or state['method']!=recipe(arm)['method'] or state['seed']!=SEED
                or state['target_reads'] or state['U_truth_reads']
                or read(path.parent/'complete.json')['status']!='SOURCE_FROZEN'):
            raise ValueError('Wrong source checkpoint')
        model.load_state_dict(state['state_dict'],strict=True)
        opts=E.optim(model) if arm=='R3' else native._optimizers(model,'ibrff',.001)
        update(model,tool,opts,iq(x,slice(8)),iq(sat[0],slice(8)),ids(y[:8]),ids(r[:8]),
               iq(data['U_s'][0],slice(8)),2,185,recipe(arm))
        print('SOURCE_SMOKE_PASS',arm,'FP32 PL .95',flush=True)


def train(c,arm):
    t0=time.monotonic()
    config=recipe(arm)
    is_r=config['method']=='riei'
    data,original=source(c)
    x,y,r=data['L_s']
    u=data['U_s'][0]
    v,vy,vr=data['V']
    lpart,vpart=native._subset(y,r),native._subset(vy,vr)
    root=Path(c['run_root'])
    out=root/'F'/arm
    out.mkdir(parents=True,exist_ok=False)
    stages=1 if is_r else 2
    write(out/'resolved_config.json',dict(c,**config,arm=arm,precision='FP32',tf32=False,amp=False,
          stages=stages,epochs_per_stage=200,lr=.0001 if is_r else .001,batch=32,
          threshold=.95,pl_last_epochs=16,initialization='scratch',input_samples=8192,
          delay=30 if is_r else 0,balanced=is_r,stage2_hsic=.0 if is_r else .04))
    print('INIT',arm,config,'scratch FP32 PL .95',flush=True)
    model,tool=init(arm)
    lx,ly,lr=cache(x),ids(y),ids(r)
    tx,tl=lx[ids(lpart)],ly[ids(lpart)]
    vx,vl=iq(v,vpart),ids(vy[vpart])
    sat=[cache(z) for z in original]
    if config['draws']==8:
        if read(root/'extra.json')!=dict(status='READY',role='L_s',seed=aug.AUG_SEED,draws=6):
            raise ValueError('Unfinished augmentation')
        draws=np.load(root/'extra.npy',mmap_mode='r',allow_pickle=False)
        if draws.shape!=(6,len(x),8192) or draws.dtype!=np.complex64:
            raise ValueError('Invalid augmentation')
        sat.extend(cache(z) for z in draws)
    rng=np.random.default_rng(SEED)
    sampler=np.random.default_rng(SEED)
    kept=seen=trajectory_seen=trajectory_accepted=0
    started=time.monotonic()
    for stage in range(1,stages+1):
        if stage==2:
            parent=base._load(out/'stage1.pt','cpu')
            model.load_state_dict(parent['weights'],strict=True)
            trajectory_seen,trajectory_accepted=parent['seen'],parent['accepted']
        opts=E.optim(model) if is_r else native._optimizers(model,'ibrff',.001)
        scheduler=None if is_r else native._scheduler(opts[0],'ibrff',IB['training'])
        best=None
        with (out/f'epochs-stage{stage}.jsonl').open('x',encoding='utf8') as log:
            for epoch in range(1,201):
                if is_r:
                    for opt in opts:
                        opt.param_groups[0]['lr']=native._riei_epoch_lr(.0001,epoch,200,.1)
                order=rng.permutation(len(x))
                if is_r:
                    order=balanced(y,sampler)
                accepted=exposed=0
                losses=[]
                draw=(epoch-1)%len(sat)
                for ii in ids(order).split(32):
                    uu=None
                    if epoch>184:
                        ui=rng.choice(len(u),size=len(ii),replace=False)
                        uu=iq(u,ui)
                        exposed+=len(ui)
                    loss,n=update(model,tool,opts,lx[ii],sat[draw][ii],ly[ii],lr[ii],uu,stage,epoch,config)
                    losses.append(loss)
                    accepted+=n
                if len(losses)!=88:
                    raise ValueError('Wrong update count')
                kept+=accepted
                seen+=exposed
                trajectory_seen+=exposed
                trajectory_accepted+=accepted
                l=validate(model,tx,tl)
                val=validate(model,vx,vl)
                if scheduler is not None and epoch>=25:
                    scheduler.step(val['nll'])
                if epoch>184:
                    rank=(-val['nll'],) if stage<stages else (val['correct'],-val['nll'])
                    if best is None or rank>best:
                        best=rank
                        torch.save(dict(run=RUN,seed=SEED,arm=arm,stage=stage,epoch=epoch,weights=model.state_dict(),
                            seen=trajectory_seen,accepted=trajectory_accepted,target_reads=0,U_truth_reads=0),
                            out/('stage1.pt' if stage<stages else 'best.pt'))
                rec=dict(epoch=epoch,stage=stage,draw=draw,train_500=l,validation_500=val,
                         U_seen=exposed,U_accepted=accepted,loss=float(torch.stack(losses).mean()),
                         lr=opts[0].param_groups[0]['lr'],seconds=time.monotonic()-started)
                log.write(json.dumps(rec,allow_nan=False)+chr(10))
                log.flush()
                print('FIT',arm,stage,epoch,l['correct'],val['correct'],accepted,round(rec['seconds'],1),flush=True)
    chosen=base._load(out/'best.pt','cpu')
    model.load_state_dict(chosen['weights'],strict=True)
    training=validate(model,lx,ly)
    validation=validate(model,cache(v),ids(vy))
    write(out/'complete.json',dict(status='SOURCE_FROZEN',arm=arm,seed=SEED,epoch=chosen['epoch'],
        train=training,validation=validation,training_U_accepted=kept,training_U_seen=seen,
        selected_U_seen=chosen['seen'],selected_U_accepted=chosen['accepted'],seconds=time.monotonic()-started,
        worker_seconds=time.monotonic()-t0,peak_gpu_bytes=torch.cuda.max_memory_allocated(),
        target_reads=0,U_truth_reads=0),state=True)


def declaration(arm):
    return dict(arm=arm,seed=SEED,status='PREDICTIONS_FROZEN',views=list(VIEWS),
                per_receiver=LIMIT,receivers=list(TARGET),target_truth_read=False)


@torch.no_grad()
def predict(c,arm):
    from .full_packet_views import native as packets, target_contract
    root=Path(c['run_root'])
    folder=root/'F'/arm
    meta=read(folder/'complete.json')
    saved=base._load(folder/'best.pt','cpu')
    if (arm not in ARMS or meta['status']!='SOURCE_FROZEN' or saved['run']!=RUN
            or saved['epoch']!=meta['epoch'] or saved['epoch'] not in range(185,201)
            or any(a['seed']!=SEED or a['arm']!=arm or a['target_reads'] or a['U_truth_reads']
                   for a in [meta,saved])):
        raise ValueError('Incorrect frozen checkpoint')
    model=init(arm)[0].eval()
    model.load_state_dict(saved['weights'],strict=True)
    target=Path(c['target_root'])
    target_contract(target)
    views=root.parent/PREVIOUS/'full_iq'
    if read(views/'complete.json')!=dict(receivers=list(TARGET),views=list(VIEWS[1:]),
                                       per_rx=LIMIT,truth_read=False):
        raise ValueError('Mismatched shared views')
    dest=root/'predictions'/arm
    dest.mkdir(parents=True,exist_ok=False)
    for rx in TARGET:
        for v in VIEWS:
            x=packets(target,rx,LIMIT) if v=='clean' else np.load(
                views/f'{rx}-{v}.npy',mmap_mode='r',allow_pickle=False)
            if x.shape!=(LIMIT,8192) or x.dtype!=np.complex64:
                raise ValueError('Wrong packet shape')
            q=torch.cat([identity(model,t) for t in cache(x).split(32)])
            if q.shape!=(LIMIT,10) or not torch.isfinite(q).all():
                raise ValueError('Invalid prediction')
            pred=np.array(q.argmax(1).tolist(),dtype=np.int16)
            np.save(dest/f'{rx}__{v}__direct.npy',pred,allow_pickle=False)
        print('BLIND_RX',arm,rx,flush=True)
    write(dest/'source.json',meta)
    write(dest/'complete.json',declaration(arm))


def job(rt,kind):
    keys=('run_root','seed','run_id','code_commit')
    keys+=('target_root',) if kind=='predict' else ('source_root','satellite_root','channel_code')
    return {k:rt[k] for k in keys}


def chain(rt,arm):
    root=Path(rt['run_root'])
    for kind in ('train','predict'):
        path=root/'configs'/f'{kind}-{arm}.json'
        write(path,job(rt,kind))
        subprocess.run([sys.executable,'-u','-m',MODULE,kind,str(path),arm],check=True)


def dispatch(rt,path):
    root=Path(rt['run_root'])
    if root.name!=RUN or root.parent.name!='runs' or Path.cwd()!=Path(rt['release_root']):
        raise ValueError('Wrong release')
    root.mkdir()
    (root/'logs').mkdir()
    state=root/'state.json'
    write(state,dict(status='SOURCE_SMOKE'))
    cfg=root/'configs/smoke.json'
    write(cfg,job(rt,'smoke'))
    while not (available:=[g for g,free,_ in slots() if free>=5200]):
        time.sleep(10)
    result=subprocess.run([sys.executable,'-u','-m',MODULE,'smoke',str(cfg)],
                           env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(available[0])))
    if result.returncode:
        write(state,dict(status='FAILED',errors=['smoke']),state=True)
        raise RuntimeError('Source smoke failed')
    with (root/'logs/cache.log').open('x') as log:
        prep=subprocess.Popen([sys.executable,'-u','-m',MODULE,'cache',str(cfg)],
            env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1',
                OMP_NUM_THREADS='1',MKL_NUM_THREADS='1'),stdout=log,stderr=subprocess.STDOUT)
    running,pending,done,failed={},list(ARMS),[],[]
    while running or pending:
        for g,(arm,p) in list(running.items()):
            if p.poll() is not None:
                (done if p.returncode==0 else failed).append(arm)
                del running[g]
        if prep.poll() not in (None,0) and 'cache' not in failed:
            failed.append('cache')
        for g,free,busy in slots() if pending and not failed else []:
            if g in running:
                continue
            choices=[arm for arm in pending if (arm.endswith('1') or prep.poll()==0)
                     and free>=(12600 if arm.startswith('R') else 6000)]
            if not choices:
                continue
            arm=choices[0]
            pending.remove(arm)
            with (root/'logs'/f'{arm}.log').open('x') as log:
                p=subprocess.Popen([sys.executable,'-u','-m',MODULE,'chain',path,arm],
                    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(g),OPENBLAS_NUM_THREADS='1',
                        OMP_NUM_THREADS='2',MKL_NUM_THREADS='2'),
                    stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
            running[g]=arm,p
            print('START',arm,g,free,p.pid,flush=True)
        status='PREDICTIONS_FROZEN' if len(done)==len(ARMS) else 'RUNNING'
        if failed:
            status='DRAINING' if running else 'FAILED'
        write(state,dict(status=status,completed=done,pending=pending,errors=failed,cache_pid=prep.pid,
              active={g:[a,p.pid] for g,(a,p) in running.items()}),state=True)
        if failed and not running:
            raise RuntimeError(failed)
        if running or pending:
            time.sleep(12)


def comparison(out):
    base_dir=out.parent.parent
    rows={}
    def metrics(result,source):
        return dict(train=source['train']['accuracy'],validation=source['validation']['accuracy'],
            six=result['six'],six_f1=result['six_f1'],
            **{v:result['views'][v]['accuracy'] for v in VIEWS})
    for method in ('riei','ibrff'):
        origin=base_dir/PREVIOUS/'readout'
        rows[method]=metrics(read(origin/f'scores-{method}-{SEED}.json'),
                             read(origin/f'predictions/{method}-{SEED}/source.json'))
    old=read(base_dir/E.RUN/'readout/scores-E.json')
    rows['E']=metrics(old,old['source'])
    diffs={}
    for arm in ARMS:
        file=out/f'scores-{arm}.json'
        if file.exists():
            result=read(file)
            rows[arm]=metrics(result,result['source'])
            refs=('riei','E') if arm.startswith('R') else ('ibrff',)
            diffs[arm]={ref:{k:100*(v-rows[ref][k]) for k,v in rows[arm].items()} for ref in refs}
    write(out/'comparison.json',dict(seed=SEED,accuracy_and_f1=rows,paired_delta_pp=diffs),state=True)


def collect(workspace,dataset):
    from .ra_author_pl_delivery import receive_row,_ssh_program,_quiet_child_options
    from .five_score import checked,score
    out=workspace/'local_artifacts'/RUN/'readout'
    out.mkdir(exist_ok=True,parents=True)
    root=read(out.parent/'release/submit.json')['run_root']
    if Path(root).name!=RUN:
        raise ValueError('Wrong run')
    conn=[_ssh_program(),'-F',str(workspace/'tools/n607_ssh_config'),'-T',
          '-o','BatchMode=yes','-o','ConnectTimeout=10','N607']
    while True:
        try:
            state=json.loads(subprocess.check_output([*conn,f'cat {root}/state.json'],
                       timeout=25,**_quiet_child_options()))
            for arm in state.get('completed',[]):
                if arm not in ARMS:
                    raise ValueError('Unknown row')
                dest=out/f'scores-{arm}.json'
                if dest.exists():
                    continue
                path=receive_row(conn,root,out,arm)
                if read(path/'complete.json')!=declaration(arm):
                    raise ValueError('Incomplete blind predictions')
                pred=np.stack([np.stack([checked(np.load(path/f'{rx}__{v}__direct.npy',allow_pickle=False))
                              for rx in TARGET]) for v in VIEWS])
                result=score(pred,dataset,out,arm,SEED)
                result.update(run_id=RUN,source=read(path/'source.json'))
                write(dest,result)
                comparison(out)
                print('SCORED',arm,result['clean'],result['six'],result['six_f1'],flush=True)
            if state['status']=='FAILED':
                raise RuntimeError(state)
            if state['status']=='PREDICTIONS_FROZEN' and set(state['completed'])==set(ARMS):
                return
        except (subprocess.CalledProcessError,subprocess.TimeoutExpired) as exc:
            print('SSH interrupted',exc,flush=True)
        time.sleep(45)


if __name__=='__main__':
    action,path=sys.argv[1:3]
    if action=='dispatch':
        dispatch(read(path),path)
    elif action=='collect':
        collect(Path(path),Path(sys.argv[3]))
    elif action=='cache':
        build_cache(read(path))
    elif action=='smoke':
        smoke(read(path))
    else:
        {'chain':chain,'train':train,'predict':predict}[action](read(path),sys.argv[3])
