"""Same-seed LoRa RIEI: optimizer ablations and held-out Full direct views."""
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
from .five_direct import slots, read, write, TARGET, VIEWS, LIMIT, RUN as PREVIOUS

RUN = '20261213-phase1-lora-riei-stability-s2026092702-m6-r02'
MODULE = 'experiments.pamf_lora_main.riei_stability'
SEED = 2026092702
# MI and cross entropy coefficients, first epoch without disentanglement through
# this epoch, and relative learning rate of the second encoder step.
ARMS = {'fast': (1.2,0,1.), 'w03': (.3,0,1.), 'w06': (.6,0,1.),
        'delay30': (1.2,30,1.), 'lr25': (1.2,0,.25), 'combined': (.6,30,.25),
        'noPL': (1.2,0,1.)}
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


def kernels(model):
    """Use 1 x K channels-last convolution in training; parameters stay 1-D."""
    from torch import nn
    def conv(layer, standard):
        def run(x):
            if not layer.training:
                return standard(x)
            a = x.unsqueeze(2).to(dtype=torch.bfloat16, memory_format=torch.channels_last)
            w = layer.weight.unsqueeze(2).to(dtype=torch.bfloat16, memory_format=torch.channels_last)
            return F.conv2d(a, w, None, (1,layer.stride[0]), (0,layer.padding[0])).squeeze(2)
        return run
    def batch_norm(layer, standard):
        def run(x):
            if not layer.training:
                return standard(x)
            layer.num_batches_tracked.add_(1)
            return F.batch_norm(x.unsqueeze(2),layer.running_mean,layer.running_var,
                layer.weight,layer.bias,True,layer.momentum,layer.eps).squeeze(2)
        return run
    for layer in model.fed.modules():
        if isinstance(layer,nn.Conv1d):
            if layer.bias is not None or layer.groups != 1 or layer.dilation != (1,):
                raise ValueError('Unexpected convolution')
            layer.forward = conv(layer,layer.forward)
        elif isinstance(layer,nn.BatchNorm1d):
            layer.forward = batch_norm(layer,layer.forward)
    model.fed.register_forward_hook(lambda m, args, z: z.float())


def optim(model):
    def adam(params):
        return torch.optim.Adam(params,lr=1e-4,weight_decay=1e-4,fused=False,foreach=False)
    return adam(list(model.ec.parameters())+list(model.rc.parameters())),adam(model.fed.parameters())


def identity(model, iq):
    return model.ec(model.fed(iq)[:,:model.emitter_feature_dim])


def step(model,opts,x,y,rx,sat,u,weight,ratio):
    heads, enc = opts
    model.train()
    heads.zero_grad(set_to_none=True)
    enc.zero_grad(set_to_none=True)
    out = model(x)
    primary = F.cross_entropy(out['emitter_logits'],y) + F.cross_entropy(out['receiver_logits'],rx)
    primary.backward()
    extra = .5*F.cross_entropy(identity(model,sat),y,label_smoothing=.01)
    extra.backward()
    accepted = 0
    pl = x.new_zeros(())
    if u is not None:
        model.eval()
        with torch.no_grad():
            conf, labels = identity(model,u).softmax(1).max(1)
            mask = conf >= .95
        model.train()
        accepted = int(mask.sum())
        if accepted:
            pl = F.cross_entropy(identity(model,u[mask]),labels[mask],reduction='sum')/len(u)
            pl.backward()
    heads.step()
    enc.step()
    second = x.new_zeros(())
    if weight:
        enc.zero_grad(set_to_none=True)
        model.ec.requires_grad_(False)
        model.rc.requires_grad_(False)
        try:
            o = model(x)
            mi = mutual_independence_loss(o['z_e'],o['z_r'],mode='cosine_abs')
            entropy = entropy_from_logits(o['cross_emitter_logits']) + entropy_from_logits(o['cross_receiver_logits'])
            second = weight*mi-weight*entropy
            second.backward()
            group = enc.param_groups[0]
            original = group['lr']
            group['lr'] = original*ratio
            enc.step()
            group['lr'] = original
        finally:
            model.ec.requires_grad_(True)
            model.rc.requires_grad_(True)
    return torch.stack([primary.detach(),extra.detach(),pl.detach(),second.detach()]),accepted


def iq(data, idx):
    return iq_tensor(np.asarray(data[idx]).copy(),'riei','cuda:0')


def cache(data):
    return torch.cat([iq(data,slice(i,i+64)) for i in range(0,len(data),64)])


def ids(x):
    return torch.tensor(x.tolist(),dtype=torch.long,device='cuda:0')


@torch.no_grad()
def evaluate(model,x,y):
    model.eval()
    q = torch.cat([identity(model,b) for b in x.split(32)])
    if q.shape!=(len(y),10) or not torch.isfinite(q).all():
        raise ValueError('Invalid source logits')
    n = int((q.argmax(1)==y).sum())
    return dict(n=len(y),correct=n,accuracy=n/len(y),nll=float(F.cross_entropy(q,y)),
                by_tx=[float((q.argmax(1)[y==i]==i).float().mean()) for i in range(10)])


def smoke(c):
    source_config(c,'fast')
    data,sat = native.common._source(c)
    x,y,r = data['L_s']
    model=build()
    p=Path(RECIPE['checkpoint'])
    record=read(p.parent/'complete.json')
    params=read(p.parent/'resolved_config.json')
    prior=base._load(p,'cpu')
    if (params['source_root']!=c['source_root'] or params['code_commit']!=RECIPE['commit']
        or record['status']!='SOURCE_FROZEN' or prior['epoch']!=198 or prior['method']!='riei'
        or prior['seed']!=SEED or prior['target_reads'] or prior['U_truth_reads']):
        raise ValueError('Unverified reference')
    model.load_state_dict(prior['state_dict'],strict=True)
    a=iq(x,slice(0,32))
    with torch.no_grad():
        expected=identity(model.eval(),a)
        kernels(model)
        torch.testing.assert_close(expected,identity(model,a),atol=0,rtol=0)
    opts=optim(model)
    for weight,ratio in ((1.2,1.),(.6,.25),(0.,1.)):
        metrics,n=step(model,opts,a,ids(y[:32]),ids(r[:32]),iq(sat[0],slice(0,32)),a,weight,ratio)
        if not torch.isfinite(metrics).all():
            raise FloatingPointError('Invalid smoke')
    print('SOURCE_ONLY_PASS',a.shape,n,torch.cuda.max_memory_allocated(),flush=True)


def train(c,arm):
    source_config(c,arm)
    started=time.monotonic()
    root=Path(c['run_root'])
    folder=root/'F'/arm
    folder.mkdir(parents=True,exist_ok=False)
    weight,delay,ratio=ARMS[arm]
    write(folder/'resolved_config.json',dict(c,arm=arm,weight=weight,delay=delay,ratio=ratio,
        input_samples=8192,variant='short_stem1d',epochs=200,lr=1e-4,weight_decay=1e-4,
        batch=32,pl_last_epochs=0 if arm=='noPL' else 16,threshold=.95,satellite_ce=.5,
        satellite_smoothing=.01,training_conv='bf16',eval_precision='fp32',
        initialization='fast-E184' if arm=='noPL' else 'scratch'))
    data,satellite=native.common._source(c)
    x,y,r=data['L_s']
    u=data['U_s'][0]
    v,vy,vr=data['V']
    li,vi=native._subset(y,r),native._subset(vy,vr)
    model=build()
    kernels(model)
    opts=optim(model)
    rng=np.random.default_rng(SEED)
    first=1
    if arm=='noPL':
        parent=base._load(root/'F/fast/e184.pt','cpu')
        if (parent['epoch']!=184 or parent['run']!=RUN or parent['seed']!=SEED or parent['arm']!='fast'
                or parent['target_reads'] or parent['U_truth_reads']):
            raise ValueError('Wrong fork')
        model.load_state_dict(parent['weights'],strict=True)
        for opt,saved in zip(opts,parent['optimizers'],strict=True):
            opt.load_state_dict(saved)
        rng.bit_generator.state=parent['rng']
        first=185
    lx,ly,lr=cache(x),ids(y),ids(r)
    sat=[cache(s) for s in satellite]
    vx,vl=iq(v,vi),ids(vy[vi])
    tx,tl=lx[ids(li)],ly[ids(li)]
    mark=time.monotonic()
    best=None
    seen=kept=0
    with (folder/'epochs.jsonl').open('x',encoding='utf8') as log:
        for epoch in range(first,201):
            rate=native._riei_epoch_lr(1e-4,epoch,200,.1)
            for opt in opts:
                opt.param_groups[0]['lr']=rate
            order=ids(rng.permutation(len(x)))
            losses=[]
            accepted=exposed=0
            for ii in order.split(32):
                uu=None
                if epoch>184:
                    ui=rng.choice(len(u),size=len(ii),replace=False)
                    if arm!='noPL':
                        uu=iq(u,ui)
                        exposed+=len(ui)
                metrics,n=step(model,opts,lx[ii],ly[ii],lr[ii],sat[(epoch-1)%2][ii],uu,
                               weight if epoch>delay else 0.,ratio)
                losses.append(metrics)
                accepted+=n
            means=torch.stack(losses).mean(0).tolist()
            if len(losses)!=88 or not np.isfinite(means).all():
                raise FloatingPointError('Invalid update count or loss')
            kept+=accepted
            seen+=exposed
            l=evaluate(model,tx,tl)
            val=evaluate(model,vx,vl)
            if epoch==184 and arm=='fast':
                tmp=folder/'e184.tmp'
                torch.save(dict(run=RUN,seed=SEED,arm=arm,epoch=epoch,weights=model.state_dict(),
                    optimizers=[o.state_dict() for o in opts],rng=rng.bit_generator.state,
                    target_reads=0,U_truth_reads=0),tmp)
                tmp.rename(folder/'e184.pt')
            if epoch>184:
                rank=(val['correct'],-val['nll'])
                if best is None or rank>best:
                    best=rank
                    torch.save(dict(run=RUN,seed=SEED,arm=arm,epoch=epoch,weights=model.state_dict(),
                        seen=seen,accepted=kept,target_reads=0,U_truth_reads=0),folder/'best.pt')
            item=dict(epoch=epoch,train_500=l,validation_500=val,lr=rate,U_accepted=accepted,
                      U_seen=exposed,losses=means,seconds=time.monotonic()-mark)
            log.write(json.dumps(item,allow_nan=False)+'\n')
            log.flush()
            print('FIT',arm,epoch,l['correct'],val['correct'],accepted,round(item['seconds'],1),flush=True)
    chosen=base._load(folder/'best.pt','cpu')
    model.load_state_dict(chosen['weights'],strict=True)
    training=evaluate(model,lx,ly)
    validation=evaluate(model,cache(v),ids(vy))
    write(folder/'complete.json',dict(status='SOURCE_FROZEN',arm=arm,seed=SEED,
           epoch=chosen['epoch'],train=training,validation=validation,
           training_U_accepted=kept,training_U_seen=seen,selected_U_seen=chosen['seen'],
           selected_U_accepted=chosen['accepted'],seconds=time.monotonic()-mark,
           worker_seconds=time.monotonic()-started,peak_gpu_bytes=torch.cuda.max_memory_allocated(),
           target_reads=0,U_truth_reads=0))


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
    while not (available:=[g for g,free,_ in slots() if free>=9000]):
        time.sleep(15)
    cfg=root/'configs/smoke.json'
    write(cfg,job(rt,'smoke'))
    smoke_run=subprocess.run([sys.executable,'-u','-m',MODULE,'smoke',str(cfg),'fast'],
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
        can_start=pending and not failed and (pending[0]!='noPL' or (root/'F/fast/e184.pt').exists())
        for g,free,busy in slots() if can_start else []:
            if g in running or free<9000 or not pending:
                continue
            arm=pending[0]
            if arm=='noPL' and not (root/'F/fast/e184.pt').exists():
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
