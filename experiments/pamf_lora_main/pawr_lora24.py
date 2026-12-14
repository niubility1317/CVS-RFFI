"""One scratch V18 practical front end. Training, prediction and local scoring are separate processes."""
import json
import os
import sys
import time
import subprocess
from pathlib import Path

import numpy as np
from . import five_direct as direct
from .five_direct import read, write, TARGET, SEEDS, VIEWS, LIMIT

RUN = '20261214-phase1-lora-pawr18-practical-m24-r01'
MOD = 'experiments.pamf_lora_main.pawr_lora24'
CROSS = '20261214-phase1-pawr-v18-crosschannel-s2026122450-r01'
STAR = '20261213-phase1-lora-star-direct-m3-r01'
PAM = '20261213-phase1-lora-pamf18-direct-m3-r01'
SAT = '20261213-phase1-lora-pamf18-sat-m3-r02'
METHODS = (*direct.METHODS, 'star', 'pamf', 'sat')
TEACHER = 2026121461
SEED = 2026121462


def setup_teacher(rt):
    from . import pamf18_sat
    w = pamf18_sat.setup(rt)
    w.BACKBONE_SEEDS[TEACHER] = 2026092701
    return w


def teacher(rt):
    import torch
    from functools import partial
    w = setup_teacher(rt)
    from .wisig_w24 import (WARM, EPOCHS, STEPS, U_BATCH, Reader, seed_all, source_inputs, dsp,
        tensor, batches, scratch_repl_lr_factor, warm_input, fast_repl, WarmGraph)
    seed = TEACHER
    row = w.TUNE_ROWS['full_lr_strong']
    out = Path(rt['run_root'])/'teacher'
    out.mkdir()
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
    opt = torch.optim.AdamW(f.parameters(),lr=row['lr'],weight_decay=row['wd'],fused=True)
    scheduler = torch.optim.lr_scheduler.LambdaLR(opt,partial(scratch_repl_lr_factor,
                   warm=WARM*STEPS,decay_end=EPOCHS*STEPS))
    rng = np.random.default_rng(721)
    gen = torch.Generator(device='cuda:0').manual_seed(seed)
    noise_gen = torch.Generator(device='cuda:0').manual_seed(seed+11)
    step = 0
    graph = WarmGraph(f)
    with (out/'epochs.jsonl').open('x',encoding='utf8') as log:
        for epoch in range(1,105):
            start_epoch = time.monotonic()
            f.train()
            joint = epoch > WARM
            if epoch == WARM+1:
                del graph
                torch.cuda.empty_cache()
            indices = cuda(np.concatenate(list(batches(yn,rn,rng)))).split(32)
            order = torch.randperm(len(u),device='cuda:0',generator=gen)[:STEPS*U_BATCH]
            sl, su, accepted = 0., 0., 0
            for i,pos in zip(indices,order.split(U_BATCH),strict=True):
                step += 1
                opt.zero_grad(set_to_none=True)
                if not joint:
                    lab = graph(warm_input(x[i],row,noise_gen),y[i])
                else:
                    lab, unlab, n = fast_repl(f,x[i],y[i],rx[i],u[pos],ur[pos],step,row)
                    su += float(unlab)
                    accepted += n
                torch.nn.utils.clip_grad_norm_(f.parameters(),5.,error_if_nonfinite=True)
                opt.step()
                scheduler.step()
                sl += float(lab)
            if step != STEPS*epoch:
                raise ValueError('Wrong W24 step count')
            rec = dict(epoch=epoch,step=step,L_loss=sl/STEPS,U_loss=su/STEPS,U_accepted=accepted,
                       U_seen=STEPS*U_BATCH if joint else 0,lr=opt.param_groups[0]['lr'],
                       update_seconds=time.monotonic()-start_epoch)
            log.write(json.dumps(rec,allow_nan=False)+chr(10))
            log.flush()
            print('TEACHER', epoch, step, rec['L_loss'], accepted, flush=True)
    if step != 9152:
        raise ValueError('Wrong teacher budget')
    torch.save(f.state_dict(), out/'final.pt')
    write(out/'frozen.json', dict(seed=seed, backbone_seed=2026092701, steps=step, initialization='scratch',
        target_reads=0, U_truth_reads=0, selection='fixed E104'))


def reader(rt):
    import torch
    w = setup_teacher(rt)
    folder = Path(rt['run_root'])/'teacher'
    if read(folder/'frozen.json') != dict(seed=TEACHER, backbone_seed=2026092701, steps=9152, initialization='scratch',
            target_reads=0, U_truth_reads=0, selection='fixed E104'):
        raise ValueError('Not the new teacher')
    f = w.Reader('cuda:0',seed=TEACHER)
    f.load_state_dict(torch.load(folder/'final.pt',map_location='cpu',weights_only=True))
    f.eval().requires_grad_(False)
    with np.load(folder/'normalization.npz') as d:
        stats = d['median'], d['scale']

    def classify(x):
        a = np.asarray(x.tolist(), dtype=np.complex64)
        b = w.dsp.encode(w.dsp.aperture(a),'full')
        return f(w.tensor(w.dsp.normalize(b,stats),'cuda:0'))[0]
    return classify


def library(project):
    # Separate the two versioned Python packages, retaining live teacher references.
    for key in list(sys.modules):
        if key == 'experiments' or key.startswith('experiments.'):
            del sys.modules[key]
    sys.path.insert(0,str(project/'releases'/(CROSS+'-release')/'experiments/pawr_v18'))
    import retrain as a
    v = a.setup(project)
    if v.p.STEPS != 2400 or v.h.weak.sync.SYNC_STEPS != 1900:
        raise ValueError('Unexpected V18 schedule')
    return a, v


def branches(v):
    import torch
    from torch import nn
    from experiments.pamf_r65_four_route.stage_polyphase import StageDistilled

    class ChirpTracker(nn.Module):
        """The parameter-free 1024-point consensus coordinates consumed by lora_gain."""
        def __init__(self):
            super().__init__()
            t = torch.arange(1024, dtype=torch.float64)/1e6
            self.register_buffer("chirp", torch.exp(2j*torch.pi*125000*(t.square()/.002048-t/2)).to(torch.complex64))

        @torch.no_grad()
        def track(self, x):
            z = torch.complex(x[:, :, 0], x[:, :, 1])
            t = torch.arange(1024, device=z.device)
            k = torch.fft.fft(z*self.chirp.conj(), n=8192).abs().argmax(-1)
            k = (k+4096) % 8192-4096
            angle = 2*torch.pi*k[..., None]*t/8192
            rot = self.chirp*torch.polar(torch.ones_like(angle), angle)
            w = z*rot.conj()
            slope = (w[..., 96:]*w[..., :-96].conj()).mean(-1).angle()/96
            angle = slope.clamp(-torch.pi/8192, torch.pi/8192)[..., None]*t
            rot = rot*torch.polar(torch.ones_like(angle), angle)
            w = z*rot.conj()
            dc = w.mean(-1, keepdim=True)
            q = (dc.squeeze(-1).abs().square()/w.abs().square().mean(-1).clamp_min(1e-8)).clamp(0, 1)
            rot = rot*torch.where(dc.abs()>1e-8, dc/dc.abs().clamp_min(1e-8), torch.ones_like(dc))
            return z*rot.conj(), rot, q

    class Dual(nn.Module):
        def __init__(self):
            super().__init__()
            self.timer = v.h.weak.sync.Timing()
            self.dura = StageDistilled()
            self.gain = nn.Module()
            self.gain.tracker = ChirpTracker()
            self.gain.core = v.q.dual.PacketUNet(across_chirps=True, center=1024)
            self.gain.core.innovation = v.q.dual.SpectralInnovation(phase_aware=True)

        def forward(self, y):
            dual = v.q.dual
            lag = self.timer.predict(y)
            aligned = v.h.weak.sync.shift(y,lag,complete=False)
            gm,g,(obs,rot,level) = dual.lora_gain(self.gain,aligned)
            dm,d = dual.dura_forward(self.dura,obs.reshape(-1,256))[:2]
            dm,d = [dual.complex_from_frames(aligned,z.reshape_as(obs)-obs,rot,level) for z in (dm,d)]
            return torch.stack((aligned,dm,d,gm,g),1)
    return Dual().cuda()


def restore_modules(v,folder):
    import torch
    modules = [branches(v), v.p.r.Recovery().cuda(), v.p.r.Recovery().cuda()]
    for name, module in zip(('branches','decorrelated','local'),modules,strict=True):
        module.load_state_dict(torch.load(folder/(name+'.pt'),map_location='cpu',weights_only=True))
        module.eval().requires_grad_(False)
    return modules[0], modules[1:]


def waveform(rt):
    import torch
    project = Path(rt['project'])
    folder = Path(rt['run_root'])/'front'
    folder.mkdir()
    a,v = library(project)
    torch.manual_seed(SEED)
    net = branches(v)
    bank,ids,_,_,_ = v.h.weak.roles(project,'lora')
    print('SOURCE_U',len(ids),'scratch',flush=True)
    pairs = list(v.p.r.trace.trace_views(project,'lora',bank,ids))
    x = pairs[0][2]
    views = torch.stack([t[0] for t in pairs])
    if views.shape != (3,1800,8192):
        raise ValueError('Unregistered waveform inputs')
    v.h.weak.sync.fit_time(net.timer,(x,views.transpose(0,1),None),'lora')
    a.train_branches(v,net,x,views,4,SEED)
    torch.save(net.state_dict(),folder/'branches.pt')
    blocks, counts = [], []
    with torch.no_grad():
        for y,z,clean in pairs:
            used = 0
            for obs,sig,truth in zip(y.split(6),z.split(6),clean.split(6),strict=True):
                raw = v.p.cf.training_triplet(obs.cuda(),sig.cuda()).flatten(0,1)
                lag = net.timer.predict(raw).reshape(len(obs),3)
                keep = (lag == lag[:,:1]).all(1)
                if not keep.any():
                    continue
                states = net(raw).reshape(len(obs),3,5,-1)[keep]
                terms,_ = v.p.cf.output_targets(states[:,:,(2,4)].transpose(1,2),truth.cuda()[keep])
                if not torch.isfinite(terms).all():
                    raise ValueError('Non-finite paired target')
                blocks.append((states[:,:2].contiguous().cpu(),terms.cpu()))
                used += len(states)
            counts.append(used)
            print('TRIPLETS',counts,flush=True)
    if counts[0] != 1800 or min(counts) == 0:
        raise ValueError('Missing source group')
    values = [torch.cat(z) for z in zip(*blocks)]
    del blocks
    history = {}
    for mode in ('decorrelated','local'):
        model,history[mode] = v.p.fit(values,mode,6)
        torch.save(model.state_dict(),folder/(mode+'.pt'))
    write(folder/'waveform.json',dict(initialization='scratch',seed=SEED,counts=counts,
          timing=1900,branches=3200,directions=2400,history=history,old_weights=0))


def gates(v,net,nets,reader,clean,views,folds,batch,classes):
    import torch
    from retrain import pack, cues
    samples=[]
    for view in views:
        for y,x,f in zip(view.split(batch),clean.split(batch),folds.split(batch),strict=True):
            t=net(y.cuda())
            data=pack(t)
            pseudo=reader(x.cuda()).argmax(1)
            sides=[]
            for k in range(2):
                arms,features,_=v.arm_data(data,k,nets)
                wave=v.probes(data["pair"][:,k],arms)
                logits=v.q.study.classified(reader,wave,64 if classes==10 else 256,classes)
                hit,margin=v.h.weak.labels(logits,pseudo)
                sides.append((features,v.targets(hit,margin),hit,data["allow"][:,k]))
            logits=v.q.study.classified(reader,torch.stack((y.cuda(),t[:,2],t[:,4]),1),batch,classes)
            hit,m=v.h.weak.labels(logits,pseudo)
            utility=.88*m/(2.+m.abs())+.12*hit.float()
            samples.append((*[torch.stack(z,1).cpu() for z in zip(*sides)],f,cues(t).cpu(),(utility[:,1:]-utility[:,:1]).cpu()))
        print("PROBES",len(samples),flush=True)
    joined=[torch.cat(z) for z in zip(*samples)]
    params,stats=v.fit(joined[:5])
    x,y=joined[-2:]
    # Train the packet reference comparison and raw bypass on the same four disjoint folds.
    # Clean examples explicitly teach zero damage without using the test split.
    clean_features=torch.cat([cues(net(t.cuda())).cpu() for t in clean.split(batch)])
    x=torch.cat([torch.cat([a,clean_features]) for a in x.chunk(2)])
    y=torch.cat([torch.cat([a,torch.zeros_like(a[:960])]) for a in y.chunk(2)])
    route=[]
    for f in range(4):
        take=folds.repeat(3)!=f
        route.append(v.d.r.paired_ridge(x.view(2,2880,-1)[:,take],y.view(2,2880,-1)[:,take],.25,False))
    return params,route,stats


def decisions(rt):
    import torch
    project = Path(rt['project'])
    folder = Path(rt['run_root'])/'front'
    teach = reader(rt)
    a,v = library(project)
    net,nets = restore_modules(v,folder)
    _,_,fit,rows,_ = v.h.weak.roles(project,'lora')
    folds = v.d.old.p.s.fit_groups(fit,rows)
    mask = folds >= 0
    if int(mask.sum()) != 960:
        raise ValueError('Changed source role')
    views = []
    for fn in (v.q.prior.prev.source_views,v.d.f.replicate):
        source = iter(fn(project,'lora',fit,rows))
        clean = next(source)[mask]
        views.extend(x[mask] for x in source)
    print('FITTING',len(views),len(clean),flush=True)
    params,route,stats = torch.no_grad()(gates)(v,net,nets,teach,clean,views,folds[mask],16,10)
    torch.save(dict(params=params,route=route),folder/'decisions.pt')
    write(folder/'frozen.json', dict(run=RUN,initialization='scratch',teacher=TEACHER,
            fit=960,draws=4,folds=4,readout='marginal',target_reads=0,U_truth_reads=0))
    print('SOURCE_FROZEN',flush=True)


def restored(rt, shard):
    import torch
    from .full_packet_views import native, target_contract
    project,root = Path(rt['project']),Path(rt['run_root'])
    folder = root/'front'
    if read(folder/'frozen.json')['run'] != RUN:
        raise ValueError('Front not frozen')
    a,v = library(project)
    net,nets = restore_modules(v,folder)
    d = torch.load(folder/'decisions.pt',map_location='cpu',weights_only=True)
    params = v.c.deploy(d['params'],'cuda')
    route = [tuple(w.cuda() for w in group) for group in d['route']]
    cache = root.parent/direct.RUN/'full_iq'
    if read(cache/'complete.json') != dict(receivers=list(TARGET),views=list(VIEWS[1:]),
                                           per_rx=LIMIT,truth_read=False):
        raise ValueError('Wrong direct cache')
    target = Path(rt['native_target_root'])
    target_contract(target)
    out = root/'restored'
    out.mkdir(exist_ok=True)
    counts = {}
    with torch.no_grad():
        for rx in TARGET[shard::5]:
            for view in VIEWS:
                x = native(target,rx,LIMIT) if view=='clean' else np.load(
                    cache/f'{rx}-{view}.npy',mmap_mode='r',allow_pickle=False)
                if x.shape != (LIMIT,8192) or x.dtype != np.complex64:
                    raise ValueError('Full packet required')
                waves,stats = [],[]
                for i in range(0,LIMIT,16):
                    y = a.as_complex(x[i:i+16]).cuda()
                    obs,info = a.infer(v,net,nets,params,route,y)
                    waves.append(obs[4].cpu())
                    stats.append(torch.stack(info,1).cpu())
                z = np.from_dlpack(torch.cat(waves))
                if z.shape != x.shape or z.dtype != x.dtype or not np.isfinite(z).all():
                    raise ValueError('Invalid restored IQ')
                key = f'{rx}-{view}'
                with (out/(key+'.npy')).open('xb') as f:
                    np.save(f,z,allow_pickle=False)
                ref,active,dose = torch.cat(stats).T
                counts[key] = dict(gain=int(ref.sum()),active=int(active.sum()),
                    dose={str(k):int((dose==k).sum()) for k in (0,30,60,120)})
                print('RESTORED',key,counts[key],flush=True)
    write(out/f'shard-{shard}.json',counts)


def prior(rt,name):
    meta = read(Path(rt['project'])/'releases'/(name+'-release')/'runtime.json')
    if meta['run_id'] != name or meta['run_root'] != str(Path(rt['run_root']).parent/name):
        raise ValueError('Unexpected direct run')
    return meta


def star_model(rt,seed):
    from .star_direct_six import parent, validate

    import torch
    from . import native_iq_train as train, native_iq_models as models, ra_author_pl as base
    from . import star_b_iq8192_compact as compact
    from .full_packet_views import native, source_contract
    from experiments.star_pamf_practical import training as star
    root = Path(rt['run_root'])
    row = f'star_b-{seed}'
    origin = root.parent / parent(seed)
    folder = origin/'F'/row
    cfg, meta = read(folder/'resolved_config.json'), read(folder/'complete.json')
    validate(cfg, seed, rt['source_root'])
    if (meta['status'] != 'SOURCE_FROZEN' or meta['checkpoint'] != 'stage1.pt'
            or cfg['code_commit'] != rt['commits'][str(seed)]):
        raise ValueError('Unknown checkpoint provenance')
    base._numerics()
    compact.configure(aligned=True)
    device = 'cuda:0'
    saved = base._load(folder/'stage1.pt', 'cpu')
    for a in (meta, saved):
        if (a['seed'] != seed or a['epoch'] != 200 or a['method'] != 'star_b'
                or a['target_reads'] or a['U_truth_reads']):
            raise ValueError('Invalid frozen model')
    model = models.build('star_b', cfg).to(device).eval()
    model.load_state_dict(saved['state_dict'], strict=True)

    @torch.no_grad()
    def infer(x, bank):
        iq = train.sample_iq(x, slice(None), 'star_b', device)
        y = star.forward(model, iq, bank=bank, stochastic=False)[1]
        if y.shape != (len(x), 10) or not torch.isfinite(y).all():
            raise ValueError('Invalid logits')
        return y.argmax(1)

    return lambda x,v: infer(x,'clean' if v=='clean' else 'sg'),32


def classifier(rt,method,seed):
    import torch
    if method in direct.METHODS:
        c = direct.job_config(prior(rt,direct.RUN),method,seed,'predict',0)
        direct.configure(c)
        model = direct.load_frozen(c,'cuda:0')[0]
        def native(x,view):
            q = direct.forward(model,method,x,'cuda:0')
            if q.shape != (len(x),10) or not torch.isfinite(q).all():
                raise ValueError('Invalid scores')
            return q.argmax(1)
        return native,64 if method=='author' else 32
    if method == 'star':
        return star_model(prior(rt,STAR),seed)
    from . import pamf18_sat, pamf18_six
    cfg = prior(rt,PAM if method=='pamf' else SAT)
    if cfg['source_root'] != rt['source_root']:
        raise ValueError('Different source')
    w = pamf18_sat.setup(cfg)
    if method == 'pamf':
        ref = cfg['refs'][str(seed)]
        name = ref['method']
        folder = Path(rt['run_root']).parent/ref['run_id']/'F'/name
        pamf18_six.validate(read(folder/'complete.json'),seed,name)
        if w.BACKBONE_SEEDS[seed] != ref['backbone_seed']:
            raise ValueError('Wrong PAMF initialization')
    elif method == 'sat':
        name = f'pamf-{seed}'
        folder = Path(cfg['run_root'])/'F'/name
        pamf18_sat.validate(read(folder/'complete.json'),seed,name)
    else:
        raise ValueError('Unknown reader')
    model = w.Reader('cuda:0',seed=seed).eval()
    model.load_state_dict(torch.load(folder/'best.pt',map_location='cpu',weights_only=True))
    with np.load(folder/'normalization.npz') as p:
        stats = p['median'],p['scale']
    def pamf(x,view):
        a = w.dsp.encode(w.dsp.aperture(x),'full')
        q = model(w.tensor(w.dsp.normalize(a,stats),'cuda:0'))[0]
        if q.shape != (len(x),10) or not torch.isfinite(q).all():
            raise ValueError('Invalid PAMF scores')
        return q.argmax(1)
    return pamf,128


def declaration(method,seed):
    return dict(run_id=RUN,method=method,seed=seed,status='PREDICTIONS_FROZEN',
        views=list(VIEWS),receivers=list(TARGET),per_rx=LIMIT,target_truth_read=False)


def predict(rt,method,seed):
    import torch
    root = Path(rt['run_root'])
    if method not in METHODS or seed not in SEEDS or not all(
            (root/f'restored/shard-{k}.json').exists() for k in range(5)):
        raise ValueError('Not a registered frozen row')
    infer,batch = classifier(rt,method,seed)
    out = root/'predictions'/f'{method}-{seed}'
    out.mkdir(parents=True)
    pred = np.empty((len(VIEWS),len(TARGET),LIMIT),dtype=np.int16)
    with torch.no_grad():
        for j,rx in enumerate(TARGET):
            for i,view in enumerate(VIEWS):
                x = np.load(root/f'restored/{rx}-{view}.npy',mmap_mode='r',allow_pickle=False)
                y = torch.cat([infer(x[k:k+batch],view) for k in range(0,LIMIT,batch)])
                if y.shape != (LIMIT,) or int(y.min())<0 or int(y.max())>=10:
                    raise ValueError('Invalid predictions')
                pred[i,j] = y.tolist()
            print('BLIND_RX',method,seed,rx,flush=True)
    np.save(out/'pred.npy',pred,allow_pickle=False)
    write(out/'complete.json',declaration(method,seed))


def dispatch(rt,path):
    root = Path(rt['run_root'])
    if root.name!=RUN or Path.cwd()!=Path(rt['release_root']):
        raise ValueError('Wrong run')
    root.mkdir()
    (root/'logs').mkdir()
    source = {k:rt[k] for k in ('source_root','project','run_root','fixed_clean_cache',
                                  'reader_release','frozen_sources','python','release_root')}
    write(root/'source.json',source)
    complete = []
    def state(status,active):
        write(root/'state.json',dict(status=status,completed=complete,
            active={k:[p.pid,gpu] for k,(p,gpu) in active.items()}),state=True)
    def stage(jobs):
        active = {}
        while jobs or active:
            for key,(proc,gpu) in list(active.items()):
                if proc.poll() is None:
                    continue
                del active[key]
                if proc.returncode:
                    state('FAILED',active)
                    raise RuntimeError(key)
                if key.startswith('predict-'):
                    complete.append(key[8:])
                print('DONE',key,flush=True)
            if jobs:
                key,*args = jobs[0]
                cmd = [rt['python'],'-u','-m',MOD,key,str(root/'source.json')
                       if key in ('teacher','waveform','decisions','smoke') else path,*map(str,args)]
                label = '-'.join([key,*map(str,args)])
                need = dict(teacher=10000,waveform=9500,decisions=9000,restore=7000,predict=5400,smoke=0)[key]
                used = {g for _,g in active.values()}
                free = [-1] if key=='smoke' else [i for i,mb,_ in direct.slots() if i not in used and mb>=need]
                if free:
                    gpu = free[0]
                    with (root/'logs'/(label+'.log')).open('x') as log:
                        proc = subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,
                            env=dict(os.environ,CUDA_VISIBLE_DEVICES='' if gpu<0 else str(gpu),
                                     OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2'))
                    active[label] = (proc,gpu)
                    jobs.pop(0)
                    print('START',label,proc.pid,gpu,flush=True)
            state('RUNNING',active)
            if active or jobs:
                time.sleep(4)
    stage([('smoke',)])
    stage([('waveform',),('teacher',)])
    stage([('decisions',)])
    stage([('restore',i) for i in range(5)])
    stage([('predict',m,s) for s in SEEDS for m in METHODS])
    state('PREDICTIONS_FROZEN',{})


def collect(workspace,dataset):
    from .five_score import _ssh_program,_quiet_child_options,receive_row,score
    output = workspace/'local_artifacts'/RUN/'readout'
    output.mkdir(exist_ok=True,parents=True)
    root = read(workspace/'local_artifacts'/RUN/'runtime.json')['run_root']
    conn = [_ssh_program(),'-F',str(workspace/'tools/n607_ssh_config'),'-T',
            '-o','BatchMode=yes','-o','ConnectTimeout=10','N607']
    allowed = {f'{m}-{s}':(m,s) for m in METHODS for s in SEEDS}
    while True:
        try:
            state = json.loads(subprocess.check_output([*conn,f'cat {root}/state.json'],
                timeout=25,**_quiet_child_options()))
            for row in state['completed']:
                method,seed = allowed[row]
                dst = output/f'scores-{row}.json'
                if dst.exists():
                    continue
                folder = receive_row(conn,root,output,row)
                if read(folder/'complete.json') != declaration(method,seed):
                    raise ValueError('Wrong prediction row')
                pred = np.load(folder/'pred.npy',allow_pickle=False)
                if pred.shape != (7,15,2000) or pred.dtype.kind not in 'iu' or pred.min()<0 or pred.max()>=10:
                    raise ValueError('Incomplete prediction matrix')
                result = score(pred,dataset,output,method,seed)
                result['run_id'] = RUN
                write(dst,result)
                print('SCORED',row,result['clean'],result['six'],result['six_f1'],flush=True)
            if state['status']=='FAILED':
                raise RuntimeError(state)
            if state['status']=='PREDICTIONS_FROZEN' and sorted(state['completed'])==sorted(allowed):
                return
        except (subprocess.CalledProcessError,subprocess.TimeoutExpired) as e:
            print('Transfer interrupted',e,flush=True)
        time.sleep(45)


def main():
    action,path,*args = sys.argv[1:]
    if action=='collect':
        return collect(Path(path),Path(args[0]))
    rt = read(path)
    if action=='dispatch':
        return dispatch(rt,path)
    import torch
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if action in ('teacher','waveform','decisions','smoke'):
        if any('target' in k or 'query' in k for k in rt):
            raise ValueError('Source task received target paths')
        if action=='smoke':
            c = direct.job_config(prior(rt,direct.RUN),'riei',direct.OLD,'smoke',0)
            direct.configure(c)
            return direct.smoke(c)
        return {'teacher':teacher,'waveform':waveform,'decisions':decisions}[action](rt)
    if action=='restore':
        return restored(rt,int(args[0]))
    if action=='predict':
        return predict(rt,args[0],int(args[1]))
    raise ValueError(action)


if __name__=='__main__':
    main()
