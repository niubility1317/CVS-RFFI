"""PGT2 editing at fixed training cost with nested coverage of source packets."""
import copy
import sys
import time
import numpy as np
import torch

import packet_memory as q
import cross_equalizer_run as bank
from cross_equalizer_run import b, dev, direct, policy, export, load, size, dispatch, decide

ROOT = b.RUNS/"20261224-phase1-iq-packet-memory-wisig-lora-m8-r01"
SEED,NOISE = 2026122413,2026122414
STEPS,SHARDS = 2400,40


def signature(side,k):
    if side not in b.SIDES or k not in q.KEYS:
        raise ValueError("Unknown packet memory study")
    memory,n = q.CONFIG[k]
    return dict(side=side,key=k,parent_key=q.PARENT,parent=str(dev.BASES[q.PARENT]/side/q.PARENT/"final.pt"),
                seed=SEED,noise_seed=NOISE,subset_seed=bank.SEED,recipe=[memory,n],packets=480*n,
                channel_pairs=240*n,epochs=SHARDS//n,observations_per_epoch=3360*n,
                steps=STEPS,cumulative_steps=4800+STEPS,U_label_reads=0,target_reads=0,f_updated=False)


def restore(side,k):
    d = ROOT/side/k
    meta = b.read(d/"frozen.json")
    if (any(meta.get(t)!=v for t,v in signature(side,k).items())
            or meta["file_bytes"]!=(d/"final.pt").stat().st_size):
        raise ValueError("Wrong parent, fit or output")
    model = q.adapt(dev.gain.q.EditBalance(q.PARENT,b.N[side]),k)
    net = load(d/"final.pt",model).eval().requires_grad_(False)
    if any(meta[field]!=v for field,v in size(net).items()):
        raise ValueError("Wrong deployment size")
    return net


@torch.no_grad()
def held(side,net,parent,ref,exact):
    ids = b.held_ids(side)
    x = b.tensor(b.roles(side,"U_s")[0][ids])
    x = x/q.rms(x)
    if len(ids)!=300 or len(np.unique(ids))!=300:
        raise ValueError("Invalid held source population")
    result = {}
    for v in b.VIEWS:
        if v=="clean":
            y = s = x
        else:
            a = np.load(b.source_parent(side)/"R0"/(v+".npy"),mmap_mode="r",allow_pickle=False)
            y,s = b.tensor(a[:,0]),b.tensor(a[:,1])
        rows = []
        for obs,sig,clean in zip(y.split(24),s.split(24),x.split(24),strict=True):
            anchor = q.advance(sig) if side=="wisig" and v!="clean" else sig
            old,new = parent(obs),net(obs)
            target = decide(ref,exact(clean),side)
            a,b1,c = [decide(ref,exact(u),side)==target for u in (obs,old,new)]
            delta = (q.rms(new-old)/q.rms(obs)).flatten()
            rows.append(torch.stack((a,b1,c,c&~b1,b1&~c,q.distance(old,clean,anchor),
                                     q.distance(new,clean,anchor),delta),1))
        t = torch.cat(rows)
        if not torch.isfinite(t).all():
            raise FloatingPointError("Nonfinite held output")
        result[v] = dict(n=len(t),raw=int(t[:,0].sum()),parent=int(t[:,1].sum()),
                         new=int(t[:,2].sum()),gain=int(t[:,3].sum()),harm=int(t[:,4].sum()),
                         parent_error=float(t[:,5].mean()),new_error=float(t[:,6].mean()),
                         change=float(t[:,7].mean()))
    return result


def fit(side,k,smoke=False):
    start = time.monotonic()
    torch.manual_seed(SEED)
    rng = torch.Generator().manual_seed(SEED)
    noise = torch.Generator(device="cuda").manual_seed(NOISE)
    memory,n = q.CONFIG[k]
    parent = dev.backbone(side,q.PARENT)
    net = q.adapt(copy.deepcopy(parent),k).cuda()
    parent = parent.cuda()
    ref,exact,transform,guard = direct.bank.first.frozen_reader(side)
    def reader(t):
        return b.forward(ref,transform(t),side)
    read = net.core.read
    params = list(read.parameters())
    base = list((read.read if memory else read).parameters())
    groups = [dict(params=base,lr=.00008)]
    if memory:
        groups.append(dict(params=[p for p in params if all(p is not v for v in base)],lr=.0005))
    opt = torch.optim.AdamW(groups,weight_decay=.001,fused=True)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.000004)
    steps,history = 0,[]
    for epoch in range(SHARDS//n):
        totals = torch.zeros(len(q.FIELDS),device="cuda")
        for j in torch.randperm(n,generator=rng).tolist():
            for y,s,x,kind in bank.batches(side,j,rng,noise,folder=ROOT):
                opt.zero_grad(set_to_none=True)
                with torch.no_grad():
                    old = parent(y)
                out = net(y)
                if smoke:
                    torch.testing.assert_close(out,old,rtol=.0001,atol=.0001)
                loss,record = q.objective(out,old,y,s,x,kind,reader)
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
                if not record.isfinite().all() or (smoke and norm<=0):
                    raise FloatingPointError("Invalid fit")
                opt.step()
                schedule.step()
                steps += 1
                totals += torch.cat((record,norm.view(1)))
                if steps in (1,10) or steps%100==0:
                    print("FIT",side,k,steps,float(loss.detach()),round(time.monotonic()-start,2),flush=True)
                if smoke:
                    with torch.no_grad():
                        torch.testing.assert_close(net(y[:4])[:1],net(y[:1]),rtol=.001,atol=.001)
                        if memory and read.out.weight.abs().max()==0:
                            raise ValueError("Inactive packet attention")
                    guard.end_reader(ref)
                    print("REAL_CHECKPOINT_NO_QUERY_PASS",side,k,size(net),flush=True)
                    return
        history.append((totals/(60*n)).tolist())
    if steps!=STEPS:
        raise ValueError("Incomplete fine-tuning")
    elapsed = time.monotonic()-start
    diagnostics = held(side,net.eval().requires_grad_(False),parent,ref,exact)
    guard.end_reader(ref)
    d = ROOT/side/k
    d.mkdir()
    net.cpu()
    export(d/"final.pt",net)
    b.save(d/"frozen.json",dict(**signature(side,k),**size(net),fit_seconds=elapsed,
           trainable=sum(p.numel() for p in params),history=history,names=list(q.FIELDS),
           file_bytes=(d/"final.pt").stat().st_size,peak_MiB=torch.cuda.max_memory_reserved()//2**20))
    b.save(d/"held.json",diagnostics)
    print("FROZEN",side,k,flush=True)


def prepare(side):
    bank.cache(side,folder=ROOT,shards=SHARDS)
    for k in ("PMR3","PMR0"):
        fit(side,k,True)
    b.save(ROOT/side/"source.json",dict(side=side,packets=19200,pairs=9600,
           target_reads=0,U_label_reads=0,reserved_MiB=torch.cuda.max_memory_reserved()//2**20))


def tasks():
    jobs = []
    for side in ("lora","wisig"):
        jobs.append((side+"-prepare-source","prepare",["prepare",side,"source"],[],[ROOT/side/"source.json"]))
        for k in reversed(q.KEYS):
            d = ROOT/side/k
            jobs.append((side+"-fit-"+k,"fit",["fit",side,k],[side+"-prepare-source"],[d/"frozen.json"]))
            jobs.append((side+"-predict-"+k,"predict",["predict",side,k],[side+"-fit-"+k],[d/"complete.json"]))
            jobs.append((side+"-score-"+k,"score",["score",side,k],[side+"-predict-"+k],[d/"paired.json"]))
    return jobs


def required(stage,side):
    if side=="wisig":
        return 4600
    if stage=="prepare":
        return 8800
    if stage=="predict":
        return 6400
    peak = b.read(ROOT/side/"source.json")["reserved_MiB"]
    return max(7650,int(peak*1.08)+1250)


if __name__=="__main__":
    if len(sys.argv)==1:
        dispatch(ROOT,tasks(),8,"packet_memory_run.py","packet_memory_run.py",set,dev.Capacity(required))
    else:
        policy()
        mode,side,key = sys.argv[1:]
        if [mode,side,key] not in [job[2] for job in tasks()]:
            raise ValueError("Unknown task")
        if mode=="score":
            dev.score_one(side,key,folder=ROOT,keys=q.KEYS)
        else:
            if side=="wisig":
                import rx_run
                rx_run.bind()
            if mode=="prepare":
                prepare(side)
            elif mode=="fit":
                fit(side,key)
            else:
                direct.predict(side,q.KEYS.index(key),root=ROOT,recipe=q,loader=restore)
