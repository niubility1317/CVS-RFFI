"""One-step submillion compression from the common eligible TCA6 teacher."""
import sys
import time
import subprocess
import numpy as np
import torch
from torch import nn

import bindings as b
import tca_compact as q
import dcr4_front_run as prev
import sfx5_mobile_run as bank
import sfx5_mobile as features
from fit import load,export,policy
from lcd6_shared_dispatch import dispatch
from frozen_guide_run import FrozenStudy
from lcf_prune_run import benchmark
from predict import decide
from panel import PANEL

ROOT = b.RUNS/"20261221-phase1-tca6-compact-wisig-lora-m24-r01"
SEED = 2026122196
EPOCHS = 6
STEPS = EPOCHS*600


def parent(side):
    return prev.restore("tc",side,"TCA6","DCR4")


def signature(side,k):
    if side not in b.SIDES or k not in q.KEYS:
        raise ValueError("Unknown side or compact arm")
    return dict(side=side,key=k,parent=str(prev.ROOTS["tc"]/side/"TCA6"/"final.pt"),parent_key="TCA6",
                recipe=list(q.CONFIG[k]),seed=SEED,steps=STEPS,packets=2400,source_observations=31200,
                U_label_reads=0,target_reads=0,f_updated=False)


def validate(side,k,obj):
    if (any(obj.get(t)!=v for t,v in signature(side,k).items())
            or obj["parameters"]!=853329 or obj["real_scalars"]!=984977):
        raise ValueError("Invalid size, teacher or source permission")


def restore(side,k):
    dest = ROOT/side/k
    validate(side,k,b.read(dest/"frozen.json"))
    return load(dest/"final.pt",q.student()).eval().requires_grad_(False)


@torch.no_grad()
def supervise(teacher,reader,transform,side,y):
    result = features.targets(teacher,y)
    logits,h = b.forward(reader,transform(result["final"]),side)
    return dict(**result,teacher_scores=logits,teacher_feature=h.flatten(1))


def frozen_reader(side):
    ref,exact,transform = b.get_reader(side)
    guard = FrozenStudy("FG04")
    guard.begin_reader(ref)
    return ref,exact,transform,guard


def prepare(side):
    info = b.read(bank.ROOT/side/"source.json")
    if (info["side"]!=side or info["target_reads"] or info["U_label_reads"]
            or info["packets"]!=2400 or info["source_observations"]!=31200):
        raise ValueError("Invalid R148 source assignment")
    ids = bank.r.bank.ids_for(side)
    origin = torch.cat([bank.physical_ids(j,ids) for j in range(8)])
    if origin.unique().numel()!=2400 or origin.min()<b.ROLES[side][0]:
        raise ValueError("Not distinct U packets")
    torch.manual_seed(SEED)
    teacher = parent(side)
    model = q.student(features.core(teacher).tc.prior.base).cuda()
    kernel = features.core(teacher.cuda()).tc.prior.base.context.kernel
    reader,exact,transform,guard = frozen_reader(side)
    early,late,aux = q.parameters(model,q.KEYS[-1])
    row = bank.bank(side,0,ids)
    ix,pack = next(bank.batches(torch.Generator().manual_seed(SEED)))
    y = row["data"]["y"][ix].cuda()
    with torch.no_grad():
        batch = dict(y=y,**supervise(teacher,reader,transform,side,y))
        batch["clean_scores"] = b.forward(reader,transform(row["x"][pack].cuda()),side)[0]
        z = model(y[:4])
        torch.testing.assert_close(z[:1],model(y[:1]),atol=.001,rtol=.001)
        decide(reader,exact(z),side)
    validate(side,q.KEYS[-1],dict(**signature(side,q.KEYS[-1]),**features.size(model)))
    loss,log = q.loss(model,q.KEYS[-1],aux,batch,reader,transform,side,kernel)
    loss.backward()
    norm = nn.utils.clip_grad_norm_(early+late,1.,error_if_nonfinite=True)
    if not log.isfinite().all() or norm<=0 or any(p.grad is not None for p in teacher.parameters()):
        raise ValueError("Invalid gradient or teacher")
    guard.end_reader(reader)
    print("REAL_CHECKPOINT_NO_QUERY_PASS",side,features.size(model),float(norm),flush=True)
    b.save(ROOT/side/"source.json",dict(side=side,teacher=signature(side,q.KEYS[0])["parent"],
           reserved_MiB=torch.cuda.max_memory_reserved()//2**20,packets=2400,source_observations=31200,
           target_reads=0,U_label_reads=0))


@torch.no_grad()
def extract(side,j):
    ids = bank.r.bank.ids_for(side)
    row = bank.bank(side,j,ids)
    teacher = parent(side).cuda()
    reader,_,transform,guard = frozen_reader(side)
    n = 32 if side=="lora" else 128
    clean = torch.cat([b.forward(reader,transform(x.cuda()),side)[0].cpu() for x in row["x"].split(n)])
    parts = []
    for y in row["data"]["y"].split(n):
        out = supervise(teacher,reader,transform,side,y.cuda())
        parts.append({k:v.cpu() for k,v in out.items()})
    data = {k:torch.cat([p[k] for p in parts]) for k in parts[0]}
    if (len(clean)!=300 or not clean.isfinite().all()
            or not all(len(v)==3900 and v.isfinite().all() for v in data.values())):
        raise ValueError("Incomplete TCA6 supervision")
    guard.end_reader(reader)
    with (ROOT/side/f"paired{j}.pt").open("xb") as f:
        torch.save(dict(side=side,shard=j,ids=row["ids"],teacher="TCA6",data=data,clean=clean),f)
    print("SOURCE",side,j,len(clean),3900,flush=True)


def source(side,j,ids):
    pair = torch.load(str(ROOT/side/f"paired{j}.pt"),map_location="cpu",mmap=True,weights_only=True)
    raw = bank.bank(side,j,ids)
    if (pair["side"]!=side or pair["shard"]!=j or pair["teacher"]!="TCA6"
            or not torch.equal(pair["ids"],raw["ids"])):
        raise ValueError("Wrong teacher order")
    pair["data"]["y"] = raw["data"]["y"]
    return pair


def fit(side,k):
    start = time.monotonic()
    torch.manual_seed(SEED)
    gen = torch.Generator().manual_seed(SEED)
    teacher = parent(side)
    base = features.core(teacher).tc.prior.base
    net = q.student(base).cuda()
    kernel = base.context.kernel.cuda()
    reader,_,transform,guard = frozen_reader(side)
    first,late,aux = q.parameters(net,k)
    params = first+late
    opt = torch.optim.AdamW([dict(params=first,lr=.00010),dict(params=late,lr=.0004)],
                            weight_decay=.001,fused=True)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.000008)
    ids = bank.r.bank.ids_for(side)
    steps,history = 0,[]
    for e in range(EPOCHS):
        total = torch.zeros(len(q.NAMES),device="cuda")
        for j in torch.randperm(8,generator=gen).tolist():
            obj = source(side,j,ids)
            for ix,pack in bank.batches(gen):
                batch = {name:v[ix].cuda() for name,v in obj["data"].items()}
                batch["clean_scores"] = obj["clean"][pack].cuda()
                opt.zero_grad(set_to_none=True)
                loss,log = q.loss(net,k,aux,batch,reader,transform,side,kernel)
                loss.backward()
                norm = nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
                if not log.isfinite().all():
                    raise FloatingPointError("Nonfinite compact objective")
                opt.step()
                schedule.step()
                steps += 1
                total += torch.cat((log,norm.view(1)))
                if steps in (1,10) or steps%150==0:
                    print("FIT",side,k,steps,float(loss.detach()),round(time.monotonic()-start,1),flush=True)
            del obj
        history.append((total/600).tolist())
    guard.end_reader(reader)
    if steps!=STEPS or any(p.grad is not None for p in teacher.parameters()):
        raise ValueError("Wrong fit or changed teacher")
    dest = ROOT/side/k
    dest.mkdir()
    net.eval().requires_grad_(False).cpu()
    export(dest/"final.pt",net)
    meta = dict(**signature(side,k),**features.size(net),names=q.NAMES,history=history,
                trainable=sum(p.numel() for p in params),file_bytes=(dest/"final.pt").stat().st_size,
                fit_seconds=time.monotonic()-start,peak_MiB=torch.cuda.max_memory_allocated()//2**20)
    validate(side,k,meta)
    b.save(dest/"frozen.json",meta)
    print("FROZEN",side,k,steps,meta["parameters"],flush=True)


@torch.no_grad()
def predict(side,key):
    dest = ROOT/side/key
    student = restore(side,key).cuda()
    reference = prev.last.restore(side,"DCR4","DGD0").cuda()
    parent = prev.stage.parent(side).cuda()
    ref,exact,unused = b.get_reader(side)
    guard = FrozenStudy("FG04")
    guard.begin_reader(ref)
    held = bank.r.held
    from sample_field import rms
    view = np.load(b.source_parent(side)/"R0"/(b.VIEWS[1]+".npy"), mmap_mode="r", allow_pickle=False)
    source = b.tensor(view[:36,0])
    models = {"DCR4":reference}
    if parent is not None:
        models["SFX5"] = parent
    models[key] = student
    measured = benchmark(models,source,exact,ref,side)
    del models
    b.save(dest/"cost.json",dict(gpu=torch.cuda.get_device_name(),measurements=measured,
           warmup=4,n=32,peak_MiB=torch.cuda.max_memory_allocated()//2**20))
    b.save(dest/"held.json",held(side, reference, student, ref, exact))
    guard.end_reader(ref)
    del reference, parent
    start = time.monotonic()
    batch = 32 if side=="lora" else 256
    data = {}
    for name,view,x,ids in b.observed(side,panel=True):
        records = []
        for i in range(0,len(x),batch):
            y = b.tensor(x[i:i+batch])
            z = student(y)
            raw, restored = (decide(ref,exact(t),side) for t in (y,z))
            delta = (z-y).abs().square().mean(1).sqrt()/rms(y).flatten()
            records.append(torch.stack((raw,restored,delta),1).cpu())
        data[name+"__"+view] = np.asarray(torch.cat(records).tolist(),dtype=np.float32)
        if view=="clean":
            data[name+"__ids"] = ids
        print("PREDICT",side,key,name,view,len(x),round(time.monotonic()-start,2),flush=True)
    guard.end_reader(ref)
    with (dest/"predictions.npz").open("xb") as f:
        np.savez_compressed(f, **data)
    b.save(dest/"complete.json",dict(side=side,arm=key,views=list(b.VIEWS),modes=["raw","restored"],
           panel=PANEL,truth_read=False,seconds=time.monotonic()-start))
    print("PREDICTIONS_FROZEN",side,key,flush=True)

def tasks():
    rows = []
    for side in ("lora","wisig"):
        def add(mode,k,deps,files):
            rows.append((side+"-"+mode+"-"+k,mode,[mode,side,k],
                         [side+"-"+d for d in deps],[ROOT/side/f for f in files]))
        add("prepare","source",[],["source.json"])
        for j in range(8):
            add("fit","source"+str(j),["prepare-source"],[f"paired{j}.pt"])
        for k in q.KEYS:
            add("fit",k,["fit-source"+str(j) for j in range(8)],[k+"/frozen.json"])
            add("predict",k,["fit-"+k],[k+"/complete.json"])
            add("score",k,["predict-"+k],[k+"/paired.json"])
        add("score","pairs",["score-"+k for k in q.KEYS],["contrasts.json"])
    return rows


def required(stage,side):
    if stage=="prepare":
        return 7600 if side=="lora" else 3500
    if stage=="predict":
        return 4400 if side=="lora" else 3000
    peak = b.read(ROOT/side/"source.json")["reserved_MiB"]
    return max(5000 if side=="lora" else 3000,int(1.15*peak)+900)


def gpu_choices(job,running):
    _,stage,(_,side,_),_,_ = job
    def query(label):
        text = subprocess.check_output(["nvidia-smi","--query-"+label,
                   "--format=csv,noheader,nounits"],text=True)
        return [[t.strip() for t in row.split(",")] for row in text.splitlines() if row.strip()]
    # Reserve the unallocated portion of each just-started job. Existing processes
    # on every visible card already count towards nvidia-smi's free memory.
    apps = query("compute-apps=pid,used_memory")
    usage = {int(pid):int(mb) for pid,mb in apps if pid.isdigit() and mb.isdigit()}
    choices = []
    need = required(stage,side)
    for idx,free,busy in query("gpu=index,memory.free,utilization.gpu"):
        card = int(idx)
        spare = int(free)
        count = 0
        for name,(proc,assigned,_,_) in running.items():
            if assigned==card:
                who,mode,_ = name.split("-",2)
                spare -= max(0,required(mode,who)-usage.get(proc.pid,0))
                count += 1
        if spare>=need:
            choices.append((count,int(busy)//25,-spare,card))
    return [v[-1] for v in sorted(choices)]



if __name__=="__main__":
    if len(sys.argv)==1:
        dispatch(ROOT,tasks(),24,"tca_compact_run.py","tca_compact_run.py",set,gpu_choices)
    else:
        policy()
        mode,side,key = sys.argv[1:]
        if side not in b.SIDES:
            raise ValueError("Invalid side")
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
                extract(side,int(key[-1]))
            elif mode=="fit":
                fit(side,key)
            elif mode=="predict":
                predict(side,key)
            else:
                raise ValueError("Unknown operation")
