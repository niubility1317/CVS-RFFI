"""Matched 6/18-channel source distillation. No PWC student is an ancestor."""
import sys
import time
import torch
from torch import nn
from functools import partial

import bindings as b
import twc_periodic_run as prev
import twc_jacobian as q
from lcd6_shared_dispatch import dispatch
from fit import load,export,policy
from sfx5_mobile import size

ROOT = b.RUNS/"20261221-phase1-twc3-jacobian-wisig-lora-m24-r01"
SEED = 2026122202
STEPS = 7200
EPOCHS = 6
PER_EPOCH = 1200
FIELDS = ("y","initial","logit","observation","final","z","edits","features")
bank = prev.bank


def signature(side,k):
    if side not in b.SIDES or k not in q.KEYS:
        raise ValueError("Unknown side or arm")
    views = q.CONFIG[k][1]
    return dict(side=side,key=k,parent=str(prev.coded.ROOT/side/"TWC3"/"final.pt"),
                parent_key="TWC3",recipe=list(q.CONFIG[k]),seed=SEED,steps=STEPS,
                packets=4800,source_observations=4800*(2*views+1),
                U_label_reads=0,target_reads=0,f_updated=False)


def validate(side,k,obj):
    if (any(obj.get(t)!=v for t,v in signature(side,k).items())
            or obj["parameters"]!=857489 or obj["real_scalars"]!=989137):
        raise ValueError("Unexpected model size or teacher")


def restore(side,k):
    folder = ROOT/side/k
    validate(side,k,b.read(folder/"frozen.json"))
    return load(folder/"final.pt",q.student(k)).eval().requires_grad_(False)


def added(side,j,ids):
    part,ix = divmod(j,16)
    if part not in (1,2):
        raise ValueError("Wrong channel set")
    shard = ix%8
    blocks = bank.r.bank.cache(side,shard,ids[shard])
    waves,clean,order = [],[],[]
    for e in (2*(ix//8),2*(ix//8)+1):
        block = blocks[bank.r.bank.schedule(True,e,shard)[0]]
        info = block["ids"].reshape(150,18,-1)
        take = q.complement(info[:,:,3],shard).view(150,2,6)[:,part-1].flatten()
        waves.append(block["raw"][0][0][:,take])
        clean.append(block["x"])
        order.append(info[:,0,0])
    physical = torch.cat(order)
    if not torch.equal(physical,prev.packet_ids(ix,ids)):
        raise ValueError("Unmatched paired observations")
    return torch.cat((torch.cat(waves,1).flatten(0,1),*clean)),physical


def enrich(reader,transform,side,batch):
    with torch.no_grad():
        data = {k:batch[k].detach() for k in FIELDS}
    g,gap = q.sensitivity(reader,transform,side,data["final"])
    return dict(**data,g=g,gap=gap)


def prepare(side):
    ids = bank.r.bank.ids_for(side)
    assigned = torch.cat([prev.packet_ids(j,ids) for j in range(16)])
    info = b.read(prev.ROOT/side/"source.json")
    if (assigned.unique().numel()!=4800 or assigned.min()<b.ROLES[side][0]
            or info["side"]!=side or info["target_reads"] or info["U_label_reads"]
            or info["teacher"]!=signature(side,q.KEYS[0])["parent"]):
        raise ValueError("Mismatched physical assignment")
    old = prev.source(side,0,ids)
    extra,order = added(side,16,ids)
    if not torch.equal(extra[-300:],old["data"]["y"][-300:]) or not torch.equal(order,old["ids"]):
        raise ValueError("Clean packet mismatch")
    teacher = prev.parent(side)
    reader,exact,transform,guard = prev.first.frozen_reader(side)
    torch.manual_seed(SEED)
    net = q.student(q.KEYS[-1],prev.features.core(teacher).tc.prior.base).cuda()
    first,late = q.groups(net)
    aux = nn.Linear(64,128).cuda()
    validate(side,q.KEYS[-1],dict(**signature(side,q.KEYS[-1]),**size(net)))
    if any(k.endswith(".codes") for k in net.state_dict()):
        raise ValueError("Unexpected discrete weights")
    ix,_ = next(bank.batches(torch.Generator().manual_seed(SEED)))
    x = extra[ix].cuda()
    with torch.no_grad():
        t = prev.supervise(teacher.cuda(),reader,transform,side,x)
        out = net(x[:4])
        torch.testing.assert_close(net(x[:1]),out[:1],rtol=.001,atol=.001)
        prev.decide(reader,exact(out),side)
    data = enrich(reader,transform,side,t)
    loss,log = q.objective(net,q.KEYS[-1],aux,data,1.)
    loss.backward()
    norm = nn.utils.clip_grad_norm_(first+late+list(aux.parameters()),1.,error_if_nonfinite=True)
    if (not log.isfinite().all() or norm<=0 or data["g"].abs().max()==0
            or any(p.grad is not None for p in teacher.parameters())):
        raise ValueError("Bad sensitivity supervision")
    guard.end_reader(reader)
    print("REAL_CHECKPOINT_NO_QUERY_PASS",side,size(net),float(norm),flush=True)
    b.save(ROOT/side/"source.json",dict(side=side,teacher=info["teacher"],packets=4800,
           source_observations=177600,U_label_reads=0,target_reads=0,
           reserved_MiB=torch.cuda.max_memory_reserved()//2**20))


def extract(side,j):
    ids = bank.r.bank.ids_for(side)
    reader,_,transform,guard = prev.first.frozen_reader(side)
    chunk = 32 if side=="lora" else 128
    parts = []
    if j<16:
        obj = prev.source(side,j,ids)
        physical = obj["ids"]
        for i in range(0,3900,chunk):
            batch = {name:obj["data"][name][i:i+chunk].cuda() for name in FIELDS}
            data = enrich(reader,transform,side,batch)
            parts.append({k:t.cpu() for k,t in data.items()})
    else:
        y,physical = added(side,j,ids)
        teacher = prev.parent(side).cuda()
        for wave in y.split(chunk):
            data = enrich(reader,transform,side,prev.supervise(teacher,reader,transform,side,wave.cuda()))
            parts.append({k:t.cpu() for k,t in data.items()})
    guard.end_reader(reader)
    data = {k:torch.cat([p[k] for p in parts]) for k in parts[0]}
    if not all(len(v)==3900 and v.isfinite().all() for v in data.values()):
        raise ValueError("Incomplete source data")
    with (ROOT/side/f"paired{j}.pt").open("xb") as f:
        torch.save(dict(side=side,shard=j,teacher="TWC3",ids=physical,data=data),f)
    print("SOURCE",side,j,len(physical),3900,flush=True)


def source(side,j,ids):
    obj = torch.load(str(ROOT/side/f"paired{j}.pt"),map_location="cpu",mmap=True,weights_only=True)
    if (obj["side"]!=side or obj["shard"]!=j or obj["teacher"]!="TWC3"
            or not torch.equal(obj["ids"],prev.packet_ids(j%16,ids))):
        raise ValueError("Mismatched teacher data or channel set")
    return obj["data"]


def channel_set(views,ep,j):
    return j if views==6 else j+16*((ep+j)%3)


def fit(side,k):
    start = time.monotonic()
    teacher = prev.parent(side)
    torch.manual_seed(SEED)
    gen = torch.Generator().manual_seed(SEED)
    net = q.student(k,prev.features.core(teacher).tc.prior.base).cuda()
    aux = nn.Linear(64,128).cuda()
    early,late = q.groups(net)
    late.extend(aux.parameters())
    params = early+late
    opt = torch.optim.AdamW([dict(params=early,lr=.00010),dict(params=late,lr=.0004)],
                            weight_decay=.001,fused=True)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.000008)
    ids = bank.r.bank.ids_for(side)
    steps,history = 0,[]
    for ep in range(EPOCHS):
        sums = torch.zeros(len(q.NAMES),device="cuda")
        for j in torch.randperm(16,generator=gen).tolist():
            obj = source(side,channel_set(q.CONFIG[k][1],ep,j),ids)
            for ix,_ in bank.batches(gen):
                data = {name:v[ix].cuda() for name,v in obj.items()}
                opt.zero_grad(set_to_none=True)
                loss,log = q.objective(net,k,aux,data,(steps+1)/STEPS)
                loss.backward()
                norm = nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
                if not log.isfinite().all():
                    raise FloatingPointError("Nonfinite sensitivity objective")
                opt.step()
                schedule.step()
                sums += torch.cat((log,norm.view(1)))
                steps += 1
                if steps in (1,10) or steps%150==0:
                    print("FIT",side,k,steps,float(loss.detach()),round(time.monotonic()-start,2),flush=True)
            del obj
        history.append((sums/PER_EPOCH).tolist())
    if steps!=STEPS or any(p.grad is not None for p in teacher.parameters()):
        raise ValueError("Incorrect schedule or teacher update")
    folder = ROOT/side/k
    folder.mkdir()
    net.eval().requires_grad_(False).cpu()
    export(folder/"final.pt",net)
    meta = dict(**signature(side,k),**size(net),names=q.NAMES,history=history,
                trainable=sum(t.numel() for t in params),file_bytes=(folder/"final.pt").stat().st_size,
                fit_seconds=time.monotonic()-start,peak_MiB=torch.cuda.max_memory_allocated()//2**20)
    validate(side,k,meta)
    b.save(folder/"frozen.json",meta)
    print("FROZEN",side,k,steps,meta["parameters"],flush=True)


def tasks():
    rows = []
    for side in ("lora","wisig"):
        def add(mode,k,deps,files):
            rows.append((side+"-"+mode+"-"+k,mode,[mode,side,k],
                         [side+"-"+d for d in deps],[ROOT/side/f for f in files]))
        add("prepare","source",[],["source.json"])
        for j in range(48):
            add("fit","source"+str(j),["prepare-source"],[f"paired{j}.pt"])
        for k in q.KEYS:
            n = 16 if q.CONFIG[k][1]==6 else 48
            add("fit",k,["fit-source"+str(j) for j in range(n)],[k+"/frozen.json"])
            add("predict",k,["fit-"+k],[k+"/complete.json"])
            add("score",k,["predict-"+k],[k+"/paired.json"])
        add("score","pairs",["score-"+k for k in q.KEYS],["contrasts.json"])
    return rows


def required(stage,side):
    if stage=="prepare":
        return 8100 if side=="lora" else 3500
    if stage=="predict":
        return 4400 if side=="lora" else 3000
    return 6150 if side=="lora" else 3000


if __name__=="__main__":
    if len(sys.argv)==1:
        dispatch(ROOT,tasks(),24,"twc_jacobian_run.py","twc_jacobian_run.py",set,
                 partial(prev.gpu_choices,budget=required))
    else:
        policy()
        mode,side,key = sys.argv[1:]
        if side not in b.SIDES:
            raise ValueError("Wrong side")
        if mode=="score":
            from score_lcd6_shared import run
            run(side,key,ROOT,q.KEYS,controls=("SFX5",))
        else:
            if side=="wisig":
                import rx_run
                rx_run.bind()
            if mode=="prepare":
                prepare(side)
            elif mode=="fit" and key.startswith("source"):
                extract(side,int(key[6:]))
            elif mode=="fit":
                fit(side,key)
            elif mode=="predict":
                prev.predict(side,key,root=ROOT,loader=restore)
            else:
                raise ValueError("Wrong operation")
