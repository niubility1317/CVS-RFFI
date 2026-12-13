"""Source-augmented six-block PAMF, native Full LoRa test."""
from pathlib import Path
import os
import sys
import time
import subprocess
import numpy as np
from .five_direct import SEEDS, TARGET, VIEWS, LIMIT, slots, read, write, RUN as PRIOR

RUN = '20261213-phase1-lora-pamf18-sat-m3-r01'
MOD = 'experiments.pamf_lora_main.pamf18_sat'



def declaration(seed):
    return dict(seed=seed, method='full_lr_strong_sat', views=list(VIEWS), receivers=list(TARGET),
                per_receiver=LIMIT, target_truth_read=False, reused_clean=False, status='PREDICTIONS_FROZEN')


def validate(a, seed, name):
    if (seed not in SEEDS or a['row'] != name or a['seed'] != seed or a['parameters'] != 233633
            or a['steps'] != 9856 or a['frozen']['epoch'] not in (100,104,108,112) or a['status'] != 'SOURCE_FROZEN'
            or a['U_truth_reads'] or a['target_reads']):
        raise ValueError('Not the designated source-frozen PAMF')



def setup(rt):
    import experiments.pamf_lora_main as package
    package.__path__.insert(0, rt['reader_release']+'/experiments/pamf_lora_main')
    from . import wisig_w24 as w
    w.activate(rt)
    return w


def satellite(rt, w, stats):
    folder = Path(rt['satellite_root'])
    meta = read(folder/'satellite_source.json')
    if (meta['role']!='L_s' or meta['status']!='SOURCE_READY' or meta['count']!=2800
            or meta['seed']!=2026112548 or meta['draws']!=2 or meta['target_reads']
            or meta['U_truth_reads'] or meta['modes']!=list(VIEWS[1:])
            or meta['source_protocol']!=w.source_contract(Path(rt['source_root']))['protocol']):
        raise ValueError('Unexpected satellite data')
    data = np.load(folder/'L_s_satellite_raw.npy', mmap_mode='r', allow_pickle=False)
    if data.shape != (2,2800,8192) or data.dtype != np.complex64:
        raise ValueError('Expected two source-only Full draws')
    def encode(z):
        return w.dsp.normalize(w.dsp.encode(w.dsp.aperture(z),'full'),stats)
    return [w.tensor(np.concatenate([encode(x[i:i+128]) for i in range(0,len(x),128)]),
                     'cuda:0') for x in data]


def warm_graph(w, model):
    import torch
    from torch.nn.functional import cross_entropy

    class PairedGraph(w.WarmGraph):
        def backward(self, pair, y):
            clean, sat = self.model(torch.cat(pair.unbind(1)))[0].chunk(2)
            loss = cross_entropy(clean,y,label_smoothing=.01)
            ce = cross_entropy(sat,y,label_smoothing=.01)
            total = loss + .68*ce
            total.backward()
            return torch.stack((total.detach(),ce.detach()))
    return PairedGraph(model)


def joint_step(model,x,y,rx,u,ur,step,row,sat):
    from .tri_clean95 import labeled_loss, unlabeled_loss, trainable
    from .w24_fast import grouped_backward, packed_views
    from torch.nn.functional import cross_entropy
    model.train()
    lab,_=labeled_loss(model,x,x,y,rx,step,ordinary_std=row['ordinary_std'],
                       clean_anchor_weight=row['clean_anchor_weight'],view_runner=packed_views)
    unlab,_,keep,_=unlabeled_loss(model,u,ur,step,3.,ordinary_std=row['ordinary_std'],
                                  view_runner=packed_views)
    ce = cross_entropy(model(sat)[0],y,label_smoothing=.01)
    lab = lab + .68*ce
    grouped_backward(lab,unlab,trainable(model))
    return lab.detach(),unlab.detach(),int(keep.sum()),ce.detach()


def train(rt, seed):
    if any('target' in k or 'query' in k or 'refs' in k for k in rt) or seed not in SEEDS:
        raise ValueError('Only source handles and registered seeds permitted')
    import torch
    from functools import partial
    w = setup(rt)
    from .wisig_w24 import (WARM,EPOCHS,STEPS,U_BATCH,VALIDATE,Reader,seed_all,source_inputs,
        BACKBONE_SEEDS,dsp,tensor,batches,clean_validation,scratch_repl_lr_factor,warm_input)
    name = f'pamf-{seed}'
    row = w.TUNE_ROWS['full_lr_strong']
    t0 = time.monotonic()
    out = Path(rt['run_root'])/'F'/name
    out.mkdir(parents=True,exist_ok=False)
    write(out/'resolved.json',dict(row=row,seed=seed,backbone_seed=BACKBONE_SEEDS[seed],
          noise_seed=seed+11,warm=WARM,epochs=EPOCHS,U_batch=U_BATCH,
          initialization='scratch',satellite_ce=.68,satellite_draws=2,satellite_seed=2026112548,parameters=233633,validation=list(VALIDATE)))
    seed_all(seed)
    f = Reader('cuda:0',seed=seed)
    seed_all(seed)
    l, (yn, rn) = source_inputs(rt, 'L_s', row['mode'])
    stats = dsp.calibration(l)
    np.savez(out/'normalization.npz', median=stats[0], scale=stats[1])
    def cuda(x):
        return tensor(x,'cuda:0')
    def iq(x):
        return cuda(dsp.normalize(x, stats))
    x, y, rx = iq(l), cuda(yn), cuda(rn)
    u, ur = source_inputs(rt, 'U_s', row['mode'])
    u, ur = iq(u), cuda(ur)
    v, (vy, vr) = source_inputs(rt, 'V', row['mode'])
    v, vy, vr = iq(v), cuda(vy), cuda(vr)
    draws = satellite(rt,w,stats)
    ready = time.monotonic()
    opt = torch.optim.AdamW(f.parameters(),lr=row['lr'],weight_decay=row['wd'],fused=True)
    scheduler = torch.optim.lr_scheduler.LambdaLR(opt,partial(scratch_repl_lr_factor,
                   warm=WARM*STEPS,decay_end=EPOCHS*STEPS))
    rng = np.random.default_rng(721)
    gen = torch.Generator(device='cuda:0').manual_seed(seed)
    noise_gen = torch.Generator(device='cuda:0').manual_seed(seed+11)
    initial = clean_validation(f,v,vy,vr)
    write(out/'initial.json',dict(V=initial,prepare_seconds=ready-t0))
    started = time.monotonic()
    best = None
    step = 0
    graph = warm_graph(w,f)
    with (out/'epochs.jsonl').open('x',encoding='utf8') as log:
        for epoch in range(1,EPOCHS+1):
            start_epoch = time.monotonic()
            f.train()
            joint = epoch > WARM
            if epoch == WARM+1:
                del graph
                torch.cuda.empty_cache()
            indices = cuda(np.concatenate(list(batches(yn,rn,rng)))).split(32)
            order = torch.randperm(len(u),device='cuda:0',generator=gen)[:STEPS*U_BATCH]
            sl, su, accepted, sat_sum = 0., 0., 0, 0.
            sat = draws[(epoch-1)%2]
            for i,pos in zip(indices,order.split(U_BATCH),strict=True):
                step += 1
                opt.zero_grad(set_to_none=True)
                if not joint:
                    lab,ce = graph(torch.stack((warm_input(x[i],row,noise_gen),sat[i]),1),y[i])
                else:
                    lab, unlab, n, ce = joint_step(f,x[i],y[i],rx[i],u[pos],ur[pos],step,row,sat[i])
                    su += float(unlab)
                    accepted += n
                torch.nn.utils.clip_grad_norm_(f.parameters(),5.,error_if_nonfinite=True)
                opt.step()
                scheduler.step()
                sl += lab
                sat_sum += ce
            if step != STEPS*epoch:
                raise ValueError('Wrong W24 step count')
            rec = dict(epoch=epoch,step=step,L_loss=float(sl)/STEPS,satellite_ce=float(sat_sum)/STEPS,satellite_batches=STEPS,U_loss=su/STEPS,U_accepted=accepted,
                       U_seen=STEPS*U_BATCH if joint else 0,lr=opt.param_groups[0]['lr'],
                       update_seconds=time.monotonic()-start_epoch)
            if epoch in VALIDATE:
                validation = clean_validation(f,v,vy,vr)
                rec['V'] = validation
                if joint and (best is None or (validation['correct'],-validation['nll']) >
                              (best['correct'],-best['nll'])):
                    best = dict(validation,epoch=epoch)
                    torch.save(f.state_dict(),out/'best.pt')
            rec.update(elapsed=time.monotonic()-started, peak_mib=torch.cuda.max_memory_allocated()/2**20)
            log.write(json.dumps(rec,allow_nan=False)+'\n')
            log.flush()
            print('PAMF18_SAT',name,epoch,step,rec.get('V',{}).get('correct'),accepted,round(rec['elapsed'],2),flush=True)
    f.load_state_dict(torch.load(out/'best.pt',map_location='cuda:0',weights_only=True),strict=True)
    training = clean_validation(f,x,y,rx)
    write(out/'complete.json',dict(status='SOURCE_FROZEN',row=name,seed=seed,steps=step,
          frozen=best,L=training,seconds=time.monotonic()-started,total_seconds=time.monotonic()-t0,
          U_truth_reads=0,target_reads=0,parameters=233633))



def worker(rt,seed,smoke=False):
    import torch
    w = setup(rt)
    root = Path(rt['run_root'])
    row = f'pamf-{seed}'
    folder = Path(rt['smoke_folder']) if smoke else root/'F'/row
    meta = read(folder/'complete.json')
    validate(meta,seed,'full_lr_strong' if smoke else row)
    model=w.Reader('cuda:0',seed=seed).eval()
    model.load_state_dict(torch.load(folder/'best.pt',map_location='cuda:0',weights_only=True),strict=True)
    with np.load(folder/'normalization.npz',allow_pickle=False) as p:
        stats=p['median'],p['scale']
    if smoke:
        l,(yn,rn)=w.source_inputs(rt,'L_s','full',32)
        u,ur=w.source_inputs(rt,'U_s','full',16)
        def iq(x):
            return w.tensor(w.dsp.normalize(x,stats),'cuda:0')
        x=iq(l)
        sat=satellite(rt,w,stats)[0][:32]
        y=w.tensor(yn[:32],'cuda:0')
        model.train()
        graph=warm_graph(w,model)
        for _ in range(5):
            model.zero_grad(set_to_none=True)
            losses=graph(torch.stack((x,sat),1),y)
        model.zero_grad(set_to_none=True)
        lab,unlab,n,ce=joint_step(model,x,y,w.tensor(rn[:32],'cuda:0'),iq(u),
             w.tensor(ur[:16],'cuda:0'),8449,w.TUNE_ROWS['full_lr_strong'],sat)
        if not torch.isfinite(losses).all() or not torch.isfinite(lab+unlab+ce):
            raise ValueError('Invalid paired loss')
        print('SOURCE_SMOKE_PASS',seed,'target_reads=0',flush=True)
        return
    target=Path(rt['native_target_root'])
    w.target_contract(target)
    cache = root.parent / PRIOR / 'full_iq'
    if read(cache/'complete.json') != dict(receivers=list(TARGET), views=list(VIEWS[1:]),
                                           per_rx=LIMIT, truth_read=False):
        raise ValueError('Incomplete Full IQ')
    out=root/'predictions'/row
    out.mkdir(parents=True,exist_ok=False)
    from concurrent.futures import ThreadPoolExecutor
    def prepare(x):
        return w.dsp.normalize(w.dsp.encode(w.dsp.aperture(x),'full'),stats)
    with torch.no_grad(), ThreadPoolExecutor(max_workers=3) as pool:
        for rx in TARGET:
            for v in VIEWS:
                x = w.native(target,rx,LIMIT) if v=='clean' else np.load(
                    cache/f'{rx}-{v}.npy',mmap_mode='r',allow_pickle=False)
                if x.shape!=(LIMIT,8192) or x.dtype!=np.complex64:
                    raise ValueError('Invalid target waveform')
                features=pool.map(prepare,(x[i:i+128] for i in range(0,LIMIT,128)))
                q=torch.cat([model(w.tensor(a,'cuda:0'))[0] for a in features])
                if q.shape!=(LIMIT,10) or not torch.isfinite(q).all():
                    raise ValueError('Invalid target logits')
                np.save(out/f'{rx}__{v}__direct.npy',np.asarray(q.argmax(1).tolist(),dtype=np.int16))
            print('BLIND_RX',seed,rx,flush=True)
    write(out/'source.json',meta)
    write(out/'complete.json',declaration(seed))


def chain(rt,seed):
    root=Path(rt['run_root'])
    for kind in ('train','predict'):
        keys=['reader_release','frozen_sources','source_root','run_root']
        keys+=['satellite_root','fixed_clean_cache'] if kind=='train' else ['native_target_root']
        cfg=root/'configs'/f'{kind}-{seed}.json'
        write(cfg,{k:rt[k] for k in keys})
        subprocess.run([sys.executable,'-u','-m',MOD,kind,str(cfg),str(seed)],check=True)


def dispatch(rt, path):
    root = Path(rt['run_root'])
    if root.name != RUN or root.parent.name != 'runs' or Path.cwd()!=Path(rt['release_root']):
        raise ValueError('Run path mismatch')
    root.mkdir()
    (root/'logs').mkdir()
    state = root/'state.json'
    write(state, dict(status='SOURCE_SMOKE'))
    while not (available := [g for g,mb,_ in slots() if mb>=8600]):
        time.sleep(12)
    smoke_cfg=root/'configs/smoke.json'
    write(smoke_cfg,{k:v for k,v in rt.items() if k!='native_target_root'})
    subprocess.run([sys.executable,'-u','-m',MOD,'smoke',str(smoke_cfg),str(SEEDS[1])],
                   env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(available[0])),check=True)
    running, pending, done, failed = {}, list(SEEDS), [], []
    while pending or running:
        for gpu,(seed,p) in list(running.items()):
            if p.poll() is not None:
                (done if p.returncode==0 else failed).append(seed)
                del running[gpu]
        for gpu, free, _ in slots() if pending and not failed else []:
            if gpu in running or free<8600 or not pending:
                continue
            seed = pending.pop(0)
            with (root/'logs'/f'{seed}.log').open('x') as f:
                p = subprocess.Popen([sys.executable,'-u','-m',MOD,'chain',path,str(seed)],
                    env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OPENBLAS_NUM_THREADS='1'),
                    stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
            running[gpu] = seed,p
            print('START',gpu,free,seed,p.pid,flush=True)
        write(state,dict(status='FAILED' if failed else ('PREDICTIONS_FROZEN' if len(done)==3 else 'RUNNING'),
            active={g:[s,p.pid] for g,(s,p) in running.items()},completed=done,errors=failed),state=True)
        if failed and not running:
            raise RuntimeError(failed)
        if running or pending:
            time.sleep(8)


def collect(workspace, dataset):
    from .ra_author_pl_delivery import receive_row, _ssh_program, _quiet_child_options
    from .five_score import checked, score
    base = workspace/'local_artifacts'
    out = base/RUN/'readout'
    out.mkdir(parents=True,exist_ok=True)
    folder = read(out.parent/'release/submit.json')['run_root']
    if Path(folder).name != RUN:
        raise ValueError('Incorrect run')
    conn = [_ssh_program(),'-F',str(workspace/'tools/n607_ssh_config'),'-T','-o','BatchMode=yes',
            '-o','ConnectTimeout=10','N607']
    while True:
        import json
        state = json.loads(subprocess.check_output([*conn, f'cat {folder}/state.json'],
            timeout=25, **_quiet_child_options()))
        for seed in state.get('completed',[]):
            row = f'pamf-{seed}'
            dest = out/f'scores-{row}.json'
            if dest.exists():
                continue
            path = receive_row(conn,folder,out,row)
            if read(path/'complete.json') != declaration(seed):
                raise ValueError('Row not frozen')
            pred = np.stack([np.stack([checked(np.load(path/f'{rx}__{v}__direct.npy',allow_pickle=False))
                for rx in TARGET]) for v in VIEWS])
            result = score(pred,dataset,out,'full_lr_strong_sat',seed)
            result.update(run_id=RUN,source=read(path/'source.json'))
            write(dest,result)
            print('SCORED',seed,result['clean'],result['six'],result['six_f1'],flush=True)
        if state['status']=='FAILED':
            raise RuntimeError(state)
        if state['status']=='PREDICTIONS_FROZEN' and sorted(state['completed'])==list(SEEDS):
            return
        time.sleep(15)


if __name__=='__main__':
    action,path = sys.argv[1:3]
    if action=='dispatch':
        dispatch(read(path),path)
    elif action in ('smoke','predict'):
        worker(read(path),int(sys.argv[3]),action=='smoke')
    elif action=='chain':
        chain(read(path),int(sys.argv[3]))
    elif action=='train':
        train(read(path),int(sys.argv[3]))
    elif action=='collect':
        collect(Path(path),Path(sys.argv[3]))
