"""FP32 RIEI: delayed disentanglement and held-out Full direct views."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
import torch
from torch.nn import functional as F

from baselines.riei_fd.losses import entropy_from_logits, mutual_independence_loss
from . import native_iq_train as native, native_iq_models as models, ra_author_pl as base
from .native_iq_full8192_adapter import iq_tensor
from . import native_iq_full8192_adapter as adapter, native_iq_riei_adamwd as adam_riei
from .five_direct import slots, read, write, TARGET, VIEWS, LIMIT, RUN as PREVIOUS

RUN = '20261214-phase1-lora-riei-fp32-abcde-s2026092702-m5-r01'
MODULE = 'experiments.pamf_lora_main.riei_fp32'
SEED = 2026092702
ARMS = {'A':30, 'B':60, 'C':30, 'E':30, 'D':30}
RECIPE = read(Path(__file__).with_name('five_recipes.json'))['riei']


def source_config(c, arm):
    base.validate_train_config(c)
    if arm not in ARMS or c['seed'] != SEED or c['run_id'] != RUN:
        raise ValueError('Wrong RIEI arm, seed or run')
    for key in ('source_root','satellite_root'):
        if c[key] != RECIPE['training'][key]:
            raise ValueError('Unmatched source data')


def build():
    base._numerics()
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    return models.build('riei', {}).cuda()


def identity(model, iq):
    return model.ec(model.fed(iq)[:,:model.emitter_feature_dim])


def iq(data, idx):
    return iq_tensor(np.asarray(data[idx]).copy(),'riei','cuda:0')


def cache(data):
    return torch.cat([iq(data,slice(i,i+64)) for i in range(0,len(data),64)])


def ids(x):
    return torch.tensor(x.tolist(),dtype=torch.long,device='cuda:0')


def weight(arm, epoch):
    if epoch <= ARMS[arm]:
        return 0.
    if arm == 'C' and epoch < 60:
        return 1.2 * (epoch - 30) / 30
    return 1.2


def balanced(y, rng):
    """Every labeled packet once. Within a batch the class counts differ by at most one."""
    order = rng.permutation(10)
    groups = [rng.permutation(np.flatnonzero(y == k)) for k in order]
    if any(len(g) != 280 for g in groups):
        raise ValueError('Incorrect LoRa source class counts')
    flat = np.stack(groups, axis=1).reshape(-1)
    return np.concatenate([rng.permutation(flat[i:i+32]) for i in range(0,len(flat),32)])


def configure():
    base._numerics()
    if (torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32
            or torch.is_autocast_enabled() or torch.get_default_dtype()!=torch.float32):
        raise ValueError('Original FP32 policy required')
    native.configure_common()
    native.iq_tensor=adapter.iq_tensor
    models.input_for=adapter.input_for


def step(model, opts, clean, satellite, labels, receivers, unlabeled, scale):
    """Keep the original forward order, BN updates, one supervised backward and two Adam states."""
    optimizer, encoder = opts
    model.train()
    optimizer.zero_grad(set_to_none=True)
    encoder.zero_grad(set_to_none=True)
    out=model(clean)
    native_loss=F.cross_entropy(out['emitter_logits'],labels)+F.cross_entropy(out['receiver_logits'],receivers)
    sat=.5*F.cross_entropy(identity(model,satellite),labels,label_smoothing=.01)
    pl,accepted=(native.common._pseudo(model,'riei',unlabeled) if unlabeled is not None
                 else (native_loss.new_zeros(()),0))
    loss=native_loss+sat+pl
    if not torch.isfinite(loss):
        raise FloatingPointError('Nonfinite source objective')
    loss.backward()
    optimizer.step()
    encoder.step()
    extra=loss.new_zeros(())
    if scale:
        heads=tuple(model.ec.parameters())+tuple(model.rc.parameters())
        for p in heads:
            p.requires_grad_(False)
        try:
            encoder.zero_grad(set_to_none=True)
            out=model(clean)
            mi=mutual_independence_loss(out['z_e'],out['z_r'],mode='cosine_abs',reduction='mean')
            entropy=entropy_from_logits(out['cross_emitter_logits'])+entropy_from_logits(out['cross_receiver_logits'])
            extra=scale*mi-scale*entropy
            if not torch.isfinite(extra):
                raise FloatingPointError('Nonfinite disentanglement')
            extra.backward()
            encoder.step()
        finally:
            for p in heads:
                p.requires_grad_(True)
    return torch.stack((native_loss.detach(),sat.detach(),pl.detach(),extra.detach())),accepted


def optim(model):
    return adam_riei.optimizers(model,'riei',.0001)


def smoke(c):
    source_config(c,'A')
    # Isolate implementation differences from nondeterministic CUDA reductions
    # in this comparison process only. Training keeps the original FP32 policy.
    os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
    torch.use_deterministic_algorithms(True)
    configure()
    data,sat=native.common._source(c)
    x,y,r=data['L_s']
    p=Path(RECIPE['checkpoint'])
    record=read(p.parent/'complete.json')
    params=read(p.parent/'resolved_config.json')
    prior=base._load(p,'cpu')
    if (params['source_root']!=c['source_root'] or params['code_commit']!=RECIPE['commit']
        or record['status']!='SOURCE_FROZEN' or prior['epoch']!=198 or prior['method']!='riei'
        or prior['seed']!=SEED or prior['target_reads'] or prior['U_truth_reads']):
        raise ValueError('Unverified reference')
    index=np.random.default_rng(SEED).permutation(len(x))[:32]
    src=iq(x,index)
    aug=iq(sat[0],index)
    a,b=cache(x)[ids(index)],cache(sat[0])[ids(index)]
    torch.testing.assert_close(src,a,atol=0,rtol=0)
    torch.testing.assert_close(aug,b,atol=0,rtol=0)
    tx,rx=ids(y[index]),ids(r[index])
    ref=adapter.build('riei',{}).cuda()
    ref.load_state_dict(prior['state_dict'],strict=True)
    model=build()
    model.load_state_dict(prior['state_dict'],strict=True)
    with torch.no_grad():
        torch.testing.assert_close(identity(ref.eval(),src),identity(model.eval(),a),atol=0,rtol=0)
    orig=native.common._step(ref,'riei',src,None,aug,tx,rx,src,*optim(ref),1,None)
    losses,n=step(model,optim(model),a,b,tx,rx,a,1.2)
    if n!=orig[1] or not torch.isfinite(losses).all():
        raise ValueError('Invalid step')
    # Retained activations use the same FP32 convolution as the checkpointed path.
    diffs=[]
    for key,v in ref.state_dict().items():
        z=model.state_dict()[key]
        if v.is_floating_point():
            diffs.append((z-v).abs().max())
            torch.testing.assert_close(z,v,rtol=1e-5,atol=1e-6)
        else:
            torch.testing.assert_close(z,v,rtol=0,atol=0)
    print('SOURCE_ONLY_PASS',src.shape,n,'max_abs_diff',torch.stack(diffs).max().item(),
          'memory',torch.cuda.max_memory_allocated(),flush=True)


def validate(model, x, y):
    """As in native.validate, reduce CE per 32-item batch in FP32 and accumulate in Python."""
    model.eval()
    with torch.no_grad():
        q=torch.cat([identity(model,a) for a in x.split(32)])
        if q.shape!=(len(y),10) or not torch.isfinite(q).all():
            raise ValueError('Malformed source logits')
        ce=[F.cross_entropy(a,b,reduction='sum') for a,b in zip(q.split(32),y.split(32),strict=True)]
        n=int((q.argmax(1)==y).sum())
        return dict(correct=n,n=len(y),accuracy=n/len(y),nll=sum(torch.stack(ce).tolist())/len(y))


@torch.no_grad()
def recalibrate(model,x,sats,y):
    """D only. BN buffers use L clean and source-L satellite draws, each side weighted 1/2."""
    layers=[b for b in model.fed.modules() if isinstance(b,torch.nn.BatchNorm1d)]
    if not layers:
        raise ValueError('Expected RIEI BN')
    model.eval()
    old=[b.momentum for b in layers]
    for b in layers:
        b.reset_running_stats()
        b.train()
    total=0
    rng=np.random.default_rng(SEED)
    for sat in sats:
        for i in ids(rng.permutation(len(y))).split(32):
            for data in (x,sat):
                total+=len(i)
                for b in layers:
                    b.momentum=len(i)/total
                model.fed(data[i])
    for layer,mom in zip(layers,old,strict=True):
        layer.momentum=mom
    model.eval()
    return total


def train(c,arm):
    source_config(c,arm)
    configure()
    started=time.monotonic()
    root=Path(c['run_root'])
    folder=root/'F'/arm
    folder.mkdir(parents=True,exist_ok=False)
    write(folder/'resolved_config.json',dict(c,arm=arm,delay=ARMS[arm],ramp=30 if arm=='C' else 0,
        bn_reestimate=arm=='D',balanced=arm=='E',precision='fp32',tf32=False,
        input_samples=8192,variant='short_stem1d',epochs=200,lr=1e-4,weight_decay=1e-4,
        batch=32,pl_last_epochs=16,threshold=.95,satellite_ce=.5,satellite_smoothing=.01,
        initialization='A/source-frozen' if arm=='D' else 'scratch'))
    data,satellite=native.common._source(c)
    x,y,r=data['L_s']
    u=data['U_s'][0]
    v,vy,vr=data['V']
    li,vi=native._subset(y,r),native._subset(vy,vr)
    model=build()
    lx,ly,lr=cache(x),ids(y),ids(r)
    sat=[cache(s) for s in satellite]
    vx,vl=iq(v,vi),ids(vy[vi])
    tx,tl=lx[ids(li)],ly[ids(li)]
    mark=time.monotonic()
    bn_seen=0
    if arm=='D':
        parent=root/'F/A'
        meta=read(parent/'complete.json')
        chosen=base._load(parent/'best.pt','cpu')
        if (meta['status']!='SOURCE_FROZEN' or chosen['epoch']!=meta['epoch']
            or chosen['run']!=RUN or chosen['arm']!='A' or chosen['seed']!=SEED
            or chosen['target_reads'] or chosen['U_truth_reads']):
            raise ValueError('Incorrect A parent')
        model.load_state_dict(chosen['weights'],strict=True)
        bn_seen=recalibrate(model,lx,sat,y)
        for name,param in model.named_parameters():
            if not torch.equal(param.cpu(),chosen['weights'][name]):
                raise ValueError('D changed a trained parameter')
        torch.save(dict(chosen,weights=model.state_dict(),arm='D',parent='A'),folder/'best.pt')
        kept,seen=meta['training_U_accepted'],meta['training_U_seen']
        print('BN_REESTIMATED',bn_seen,flush=True)
    else:
        opts=optim(model)
        rng=np.random.default_rng(SEED)
        sampler=np.random.default_rng(SEED)
        best=None
        seen=kept=0
        with (folder/'epochs.jsonl').open('x',encoding='utf8') as log:
            for epoch in range(1,201):
                rate=native._riei_epoch_lr(1e-4,epoch,200,.1)
                for opt in opts:
                    opt.param_groups[0]['lr']=rate
                order=rng.permutation(len(x))
                # A-E share U sampling. E changes only the order of labeled packets.
                if arm=='E':
                    order=balanced(y,sampler)
                losses=[]
                accepted=exposed=0
                scale=weight(arm,epoch)
                for ii in ids(order).split(32):
                    uu=None
                    if epoch>184:
                        ui=rng.choice(len(u),size=len(ii),replace=False)
                        uu=iq(u,ui)
                        exposed+=len(ui)
                    metrics,n=step(model,opts,lx[ii],sat[(epoch-1)%2][ii],ly[ii],lr[ii],uu,scale)
                    losses.append(metrics)
                    accepted+=n
                means=torch.stack(losses).mean(0).tolist()
                if len(losses)!=88 or not np.isfinite(means).all():
                    raise FloatingPointError('Invalid update count or loss')
                kept+=accepted
                seen+=exposed
                l=validate(model,tx,tl)
                val=validate(model,vx,vl)
                if epoch>184:
                    rank=(val['correct'],-val['nll'])
                    if best is None or rank>best:
                        best=rank
                        torch.save(dict(run=RUN,seed=SEED,arm=arm,epoch=epoch,weights=model.state_dict(),
                            seen=seen,accepted=kept,target_reads=0,U_truth_reads=0),folder/'best.pt')
                item=dict(epoch=epoch,train_500=l,validation_500=val,lr=rate,U_accepted=accepted,
                          U_seen=exposed,losses=means,weight=scale,seconds=time.monotonic()-mark)
                log.write(json.dumps(item,allow_nan=False)+'\n')
                log.flush()
                print('FIT',arm,epoch,l['correct'],val['correct'],accepted,scale,round(item['seconds'],1),flush=True)
    chosen=base._load(folder/'best.pt','cpu')
    model.load_state_dict(chosen['weights'],strict=True)
    training=validate(model,lx,ly)
    validation=validate(model,cache(v),ids(vy))
    write(folder/'complete.json',dict(status='SOURCE_FROZEN',arm=arm,seed=SEED,
           epoch=chosen['epoch'],train=training,validation=validation,bn_exposures=bn_seen,
           training_U_accepted=kept,training_U_seen=seen,selected_U_seen=chosen['seen'],
           selected_U_accepted=chosen['accepted'],seconds=time.monotonic()-mark,
           worker_seconds=time.monotonic()-started,peak_gpu_bytes=torch.cuda.max_memory_allocated(),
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
    model=build().eval()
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
    keys+=('target_root',) if kind=='predict' else ('source_root','satellite_root')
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
    while not (available:=[g for g,free,_ in slots() if free>=12600]):
        time.sleep(15)
    cfg=root/'configs/smoke.json'
    write(cfg,job(rt,'smoke'))
    smoke_run=subprocess.run([sys.executable,'-u','-m',MODULE,'smoke',str(cfg),'A'],
                   env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(available[0])))
    if smoke_run.returncode:
        write(state,dict(status='FAILED',errors=['smoke']),state=True)
        raise RuntimeError('Source smoke failed')
    running,pending,done,failed={},list(ARMS),[],[]
    while running or pending:
        for g,(arm,p) in list(running.items()):
            if p.poll() is not None:
                (done if p.returncode==0 else failed).append(arm)
                del running[g]
        can_start=pending and not failed and (pending[0]!='D' or (root/'F/A/complete.json').exists())
        for g,free,busy in slots() if can_start else []:
            if g in running or free<12600 or not pending:
                continue
            arm=pending[0]
            if arm=='D' and not (root/'F/A/complete.json').exists():
                break
            pending.pop(0)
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
        write(state,dict(status=status,completed=done,pending=pending,errors=failed,
              active={g:[a,p.pid] for g,(a,p) in running.items()}),state=True)
        if failed and not running:
            raise RuntimeError(failed)
        if running or pending:
            time.sleep(15)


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
    elif action=='smoke':
        smoke(read(path))
    else:
        {'chain':chain,'train':train,'predict':predict}[action](read(path),sys.argv[3])
