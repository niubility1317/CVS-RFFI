"""Paired same-channel training on four receivers. The fifth is diagnostic only."""
import sys
import time
import numpy as np
import torch
import os
import band_repair_run as dev
import btl1_residual_run as bank
from band_repair_run import b, policy, export, load, size, direct, large
from risk_field_run import load_order
from predict import decide

STUDY = os.environ.get("REC_FRAME_STUDY","SFQ")
if STUDY=="SFQ":
    import frame_guard as q
    ROOT = b.RUNS/"20261226-phase1-iq-frameguard-wisig-lora-m8-r01"
elif STUDY=="SFP":
    import frame_phase as q
    ROOT = b.RUNS/"20261226-phase1-iq-framephase-wisig-lora-m6-r01"
elif STUDY=="FSV":
    import folded_edit as q
    ROOT = b.RUNS/"20261226-phase1-iq-folded-wisig-lora-m8-r01"
elif STUDY=="JSP":
    import midpoint_edit as q
    ROOT = b.RUNS/"20261226-phase1-iq-midpoint-wisig-lora-m8-r01"
elif STUDY=="FLV":
    import flow_edit as q
    ROOT = b.RUNS/"20261226-phase1-iq-flow-wisig-lora-m8-r01"
elif STUDY=="DMX":
    import mode_couple as q
    ROOT = b.RUNS/"20261226-phase1-iq-modecouple-wisig-lora-m8-r01"
elif STUDY=="ZNT":
    import channel_target as q
    import channel_teacher
    ROOT = b.RUNS/"20261227-phase1-iq-channelteacher-wisig-lora-m8-r01"
else:
    raise ValueError("Unknown frame study")
SEED = 2026122609
EPOCHS = 2
STEPS = EPOCHS*16*120


def signature(side, k):
    if side not in b.SIDES or k not in q.KEYS:
        raise ValueError("Unknown dataset or recipe")
    return dict(side=side, key=k, recipe=q.CONFIG[k], parent_key=q.PARENT,
                parent=str(large.ROOT/side/q.PARENT/"final.pt"), seed=SEED,
                packets=3840, source_observations=49920, noise_pairs=23040,
                held_packets=960, held_rx=8 if side=="wisig" else 4,
                cached_stages=str(bank.ROOT/side), steps=STEPS, new_steps=STEPS,
                target_reads=0, U_label_reads=0, f_updated=False)


def restore(side, k):
    d = ROOT/side/k
    meta = b.read(d/"frozen.json")
    if (any(meta.get(t)!=v for t,v in signature(side,k).items())
            or meta["file_bytes"]!=(d/"final.pt").stat().st_size):
        raise ValueError("Wrong frozen recipe, receiver or model")
    model = q.Recovery(k, large.q.Factor(q.PARENT,b.N[side]), b.N[side])
    load(d/"final.pt",model).eval().requires_grad_(False)
    if any(meta[t]!=v for t,v in size(model).items()):
        raise ValueError("Mismatched export")
    return model


def assignment(side):
    ids = direct.physical(side)
    src = b.source_parent(side)
    groups,_ = load_order(side,src,np.load(src/"mate.npy",allow_pickle=False),b.ROLES[side][0])
    return ids, torch.tensor(groups.tolist(),dtype=torch.long)


def split(item, groups, held_rx):
    rx = groups[item["ids"]]
    names, counts = rx.unique(return_counts=True)
    if (len(names)!=5 or int(names[-1])!=held_rx or not (counts==60).all()
            or item["ids"].unique().numel()!=300):
        raise ValueError("Invalid receiver allocation")
    return torch.where(rx!=held_rx)[0], torch.where(rx==held_rx)[0]


def batches(packets, rng):
    # Shuffle the channel pairs independently of the order of the clean anchors.
    ix = (6*packets[:,None]+torch.arange(6)).flatten()
    order = ix[torch.randperm(len(ix),generator=rng)]
    anchors = packets[torch.randperm(len(packets),generator=rng)]
    for a,c in zip(order.split(12),anchors.split(2),strict=True):
        yield torch.cat((a,a+1800,3600+c)), torch.cat((a//6,a//6,c))


def batch(item, index, phys):
    d = item["data"]
    return (d["y"][index].cuda(), d["final"][index].cuda(), d["y"][3600+phys].cuda(),
            item["clean"][phys].cuda(), d["teacher_scores"][index].cuda())


@torch.no_grad()
def diagnostic(side, net, ref, exact, ids, groups, held_rx):
    # Predict a gain, a lost repair and a lost joint hit in each of 16 observable bins.
    # Values are diagnostic only and never control inference or checkpoint selection.
    rows = []
    for j in range(16):
        item = bank.source(side,j,ids)
        train, held = split(item,groups,held_rx)
        for is_held, packets in enumerate((train[::4],held)):
            for ix,pack in batches(packets,torch.Generator().manual_seed(SEED+j)):
                y,base,x,_,_ = batch(item,ix,pack)
                z = net.correct(y,base)
                goal = decide(ref,exact(x),side)
                raw,old,new = [decide(ref,exact(t),side)==goal for t in (y,base,z)]
                err0,err1 = q.wave_error(base,x),q.wave_error(z,x)
                delta = (q.rms(z-base)/q.rms(base)).flatten()
                gap = q.wave_error(y,base)
                key = 4*(gap[:,None]>y.real.new_tensor([.02,.1,.4])).sum(1)
                key += (delta[:,None]>y.real.new_tensor([.005,.02,.05])).sum(1)
                scene = torch.where(ix<3600,ix%6+1,0).cuda()
                rows.append(torch.stack((key,scene,~old & new,old & ~raw & ~new,
                             old & raw & ~new,err0,err1,delta,old,new,
                             torch.full_like(key,is_held)),1).cpu())
    a = torch.cat(rows).double()
    if not a.isfinite().all() or a.shape!=(24960,11):
        raise ValueError("Incomplete calibration diagnostics")
    train,held = a[a[:,-1]==0],a[a[:,-1]==1]
    rates = []
    for i in range(16):
        block = train[train[:,0]==i,2:5]
        rates.append((block.sum(0)+train[:,2:5].mean(0)*10)/(len(block)+10))
    rates = torch.stack(rates)
    def report(sub):
        score = rates[sub[:,0].long()]
        return dict(n=len(sub), gain_lossRepair_lossJoint=sub[:,2:5].sum(0).tolist(),
                    estimated=score.sum(0).tolist(), brier=(score-sub[:,2:5]).square().mean(0).tolist(),
                    wave_before_after_step=sub[:,5:8].mean(0).tolist(),
                    base_new_agree=sub[:,8:10].sum(0).tolist())
    return dict(rx=held_rx, rates=rates.tolist(), six=report(held[held[:,1]>0]),
                views={v:report(held[held[:,1]==i]) for i,v in enumerate(b.VIEWS)})


@torch.no_grad()
def build_midpoints(side,parent,ids,groups,held_rx):
    started = time.monotonic()
    for j in range(16):
        item = bank.source(side,j,ids)
        train,_ = split(item,groups,held_rx)
        keys = q.indices(train)
        wave = item["data"]["y"]
        values = torch.cat([q.midpoint(parent,wave,ix).cpu() for ix in keys.split(24 if side=="lora" else 128)])
        if values.shape!=(1440,b.N[side]) or not values.isfinite().all():
            raise ValueError("Incomplete source midpoint teacher")
        with (ROOT/side/f"midpoint{j}.pt").open("xb") as f:
            torch.save((keys,values),f)
        print("MIDPOINT",side,j+1,(j+1)*1440,flush=True)
    return dict(midpoints=23040,midpoint_seconds=time.monotonic()-started)


def fit(side,k,smoke=False):
    started = time.monotonic()
    info = signature(side,k)
    ids, groups = assignment(side)
    parent = dev.backbone(side,q.PARENT)
    torch.manual_seed(SEED)
    net = q.Recovery(k,parent,b.N[side]).eval().cuda()
    ref,exact,transform,guard = direct.bank.first.frozen_reader(side)
    def reader(z):
        return b.forward(ref,transform(z),side)[0]
    opt = torch.optim.AdamW(net.frames.parameters(),lr=.0006,weight_decay=.01,fused=True)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.00002)
    rng = torch.Generator().manual_seed(SEED)
    steps, history = 0,[]
    for ep in range(EPOCHS):
        for j in torch.randperm(16,generator=rng).tolist():
            item = bank.source(side,j,ids)
            train,held = split(item,groups,info["held_rx"])
            if STUDY=="JSP" and not smoke:
                cache = torch.load(ROOT/side/f"midpoint{j}.pt",map_location="cpu",weights_only=True)
                if not torch.equal(cache[0],q.indices(train)):
                    raise ValueError("Wrong midpoint training rows")
            if STUDY=="ZNT" and not smoke:
                cache = channel_teacher.cache(ROOT,side,j,train,k in q.KEYS[1::2])
            total = torch.zeros(7 if STUDY=="FLV" else 6,device="cuda")
            for ix,pack in batches(train,rng):
                y,base,x,c,t = batch(item,ix,pack)
                opt.zero_grad(set_to_none=True)
                if STUDY=="FLV":
                    loss,log = q.training(net,y,base,x,c,t,reader)
                else:
                    z = net.correct(y,base)
                    target = x
                    if STUDY=="JSP":
                        mid = q.midpoint(parent,item["data"]["y"],ix[:12]) if smoke else q.take(cache,ix).cuda()
                        target = q.teacher(k,mid,base)
                    if STUDY=="ZNT":
                        center = (channel_teacher.smoke(side,j,ids,item,train,parent,ix)
                                  if smoke else channel_teacher.take(cache,ix).cuda())
                        target = q.target(center,base)
                    loss, log = q.objective(k,z,target,base,c,t,reader,y,12)
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(net.frames.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                schedule.step()
                total += log
                steps += 1
                if smoke:
                    if norm<=0 or not log.isfinite().all():
                        raise ValueError("Invalid fitting gradients")
                    with torch.no_grad():
                        torch.testing.assert_close(parent(y[:4]),base[:4],atol=.002,rtol=.002)
                        torch.testing.assert_close(reader(x),c,atol=.003,rtol=.003)
                        torch.testing.assert_close(reader(base),t,atol=.003,rtol=.003)
                        sample = net(y[:4])
                        torch.testing.assert_close(sample[:1],net(y[:1]),atol=.001,rtol=.001)
                        decide(ref,exact(sample),side)
                    extra = {}
                    if STUDY=="ZNT":
                        print("REAL_CHECKPOINT_NO_QUERY_PASS",side,k,flush=True)
                        extra = channel_teacher.build(ROOT,side,parent,reader,ids,groups,info["held_rx"],split)
                    guard.end_reader(ref)
                    if STUDY=="JSP":
                        print("REAL_CHECKPOINT_NO_QUERY_PASS",side,k,flush=True)
                        extra = build_midpoints(side,parent,ids,groups,info["held_rx"])
                    b.save(ROOT/side/"source.json",dict(side=side, target_reads=0,U_label_reads=0,
                           reserved_MiB=torch.cuda.max_memory_reserved()//2**20,**size(net),**extra))
                    if STUDY not in ("JSP","ZNT"):
                        print("REAL_CHECKPOINT_NO_QUERY_PASS",side,size(net),flush=True)
                    return
            if not total.isfinite().all():
                raise FloatingPointError("Nonfinite training trace")
            history.append(dict(epoch=ep+1,shard=j,steps=steps,loss=(total/120).tolist()))
            print("FIT",side,k,history[-1],flush=True)
    if steps!=STEPS or any(p.grad is not None for p in parent.parameters()):
        raise ValueError("Wrong fit budget or modified backbone")
    trained = time.monotonic()
    net.requires_grad_(False)
    result = diagnostic(side,net,ref,exact,ids,groups,info["held_rx"])
    guard.end_reader(ref)
    d = ROOT/side/k
    d.mkdir()
    export(d/"final.pt",net.cpu())
    b.save(d/"held.json",result)
    b.save(d/"frozen.json",dict(**info,**size(net),history=history,fit_seconds=trained-started,
            diagnostic_seconds=time.monotonic()-trained,trainable=sum(p.numel() for p in net.frames.parameters()),
            file_bytes=(d/"final.pt").stat().st_size,peak_MiB=torch.cuda.max_memory_reserved()//2**20))
    print("FROZEN",side,k,result["six"],flush=True)


def tasks():
    jobs = []
    for side in ("lora","wisig"):
        jobs.append((side+"-prepare-source","prepare",["prepare",side,"source"],[],[ROOT/side/"source.json"]))
    for k in reversed(q.KEYS):
        for side in ("lora","wisig"):
            previous = side+"-prepare-source"
            for mode,file in (("fit","frozen.json"),("predict","complete.json"),("score","paired.json")):
                name = side+"-"+mode+"-"+k
                jobs.append((name,mode,[mode,side,k],[previous],[ROOT/side/k/file]))
                previous = name
    return jobs


def required(stage,side):
    if stage=="prepare":
        return 10500 if side=="lora" else 5800
    peak = b.read(ROOT/side/"source.json")["reserved_MiB"]
    floor = (7800 if side=="lora" else 4800) if stage=="predict" else (7100 if side=="lora" else 3900)
    return max(floor,int(peak*1.2)+1800)


if __name__=="__main__":
    if len(sys.argv)==1:
        from rec_dispatch import dispatch
        dispatch(ROOT,tasks(),2*len(q.KEYS),"frame_guard_run.py",required)
    else:
        policy()
        mode,side,key = sys.argv[1:]
        if [mode,side,key] not in [job[2] for job in tasks()]:
            raise ValueError("Invalid job")
        if mode=="score":
            dev.score_one(side,key,folder=ROOT,keys=q.KEYS)
        else:
            if side=="wisig":
                import rx_run
                rx_run.bind()
            if mode=="prepare":
                fit(side,q.KEYS[-1],True)
            elif mode=="fit":
                fit(side,key)
            else:
                direct.predict(side,q.KEYS.index(key),root=ROOT,recipe=q,loader=restore)
