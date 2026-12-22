"""Train a complete index-free recovery graph from the approved TWC3 parent."""
import sys
import time
import subprocess
import numpy as np
import torch
from torch import nn
from torch.nn.utils import parametrize

import bindings as b
import twc_periodic as q
import tca_compact_run as first
from tca_dualframe_run import packet_ids,source_waves
import dcr4_front_run as prev
import dcr4_tied_run as coded
import sfx5_mobile_run as bank
import sfx5_mobile as features
from fit import load,export,policy
from lcd6_shared_dispatch import dispatch
from frozen_guide_run import FrozenStudy
from lcf_prune_run import benchmark
from predict import decide
from panel import PANEL

ROOT = b.RUNS/"20261221-phase1-twc3-periodic-wisig-lora-m24-r01"
SEED = 2026122201
EPOCHS = 4
STEPS = EPOCHS*1200


def signature(side,k):
    if side not in b.SIDES or k not in q.KEYS:
        raise ValueError("Wrong dataset or student")
    return dict(side=side,key=k,parent=str(coded.ROOT/side/"TWC3"/"final.pt"),parent_key="TWC3",
                recipe=list(q.CONFIG[k]),seed=SEED,steps=STEPS,packets=4800,source_observations=62400,
                U_label_reads=0,target_reads=0,f_updated=False)


def validate(side,k,obj):
    if (any(obj.get(t)!=v for t,v in signature(side,k).items())
            or obj["parameters"]!=857489 or obj["real_scalars"]!=989137):
        raise ValueError("Invalid student or lineage")


def restore(side,k):
    path = ROOT/side/k
    validate(side,k,b.read(path/"frozen.json"))
    return load(path/"final.pt",q.PeriodicStudent(k)).eval().requires_grad_(False)


@torch.no_grad()
def parent(side,probe=None):
    model = coded.restore(side,"TWC3","ECA3")
    expected = model(probe) if probe is not None else None
    # Materialize the approved teacher before copying its observation front.
    for m in list(model.modules()):
        if parametrize.is_parametrized(m,"weight"):
            parametrize.remove_parametrizations(m,"weight",leave_parametrized=True)
    if model.training or any(p.requires_grad for p in model.parameters()):
        raise ValueError("Teacher must stay frozen")
    if probe is not None:
        torch.testing.assert_close(model(probe),expected,atol=0.,rtol=0.)
    return model


@torch.no_grad()
def supervise(teacher,reader,transform,side,y):
    base = features.core(teacher).tc.prior.base
    initial,_,logit,_ = base.parts(y,"context")
    observation = base.context(y,initial,logit)
    return dict(y=y,initial=initial,logit=logit,observation=observation,
                **first.supervise(teacher,reader,transform,side,y))


def prepare(side):
    ids = bank.r.bank.ids_for(side)
    full = torch.cat([packet_ids(j,ids) for j in range(16)])
    if full.unique().numel()!=4800 or full.min()<b.ROLES[side][0]:
        raise ValueError("Not distinct U packets")
    src,clean,row = source_waves(side,8,ids)
    ix,pack = next(bank.batches(torch.Generator().manual_seed(SEED)))
    y = src[ix].cuda()
    teacher = parent(side,src[ix[:2]])
    reader,exact,transform,guard = first.frozen_reader(side)
    torch.manual_seed(SEED)
    model = q.PeriodicStudent(q.KEYS[-1],features.core(teacher).tc.prior.base).cuda()
    original,fresh = q.groups(model)
    aux = nn.Linear(64,128).cuda()
    validate(side,q.KEYS[-1],dict(**signature(side,q.KEYS[-1]),**features.size(model)))
    if any(k.endswith(".codes") for k in model.state_dict()):
        raise ValueError("Inherited index table")
    with torch.no_grad():
        batch = supervise(teacher.cuda(),reader,transform,side,y)
        batch["clean_scores"] = b.forward(reader,transform(clean[pack].cuda()),side)[0]
        expected = model.details(y,batch["initial"],batch["logit"])[0]
        torch.testing.assert_close(model(y[:1]),expected[:1],atol=.001,rtol=.001)
        decide(reader,exact(expected[:4]),side)
    loss,log = q.objective(model,q.KEYS[-1],aux,batch,reader,transform,side,1.)
    loss.backward()
    norm = nn.utils.clip_grad_norm_(original+fresh+list(aux.parameters()),1.,error_if_nonfinite=True)
    if not log.isfinite().all() or norm<=0 or any(p.grad is not None for p in teacher.parameters()):
        raise ValueError("Invalid training gradients")
    guard.end_reader(reader)
    print("REAL_CHECKPOINT_NO_QUERY_PASS",side,features.size(model),float(norm),flush=True)
    b.save(ROOT/side/"source.json",dict(side=side,teacher=signature(side,q.KEYS[0])["parent"],
           reserved_MiB=torch.cuda.max_memory_reserved()//2**20,packets=4800,source_observations=62400,
           target_reads=0,U_label_reads=0))


@torch.no_grad()
def extract(side,j):
    ids = bank.r.bank.ids_for(side)
    y,x,physical = source_waves(side,j,ids)
    if len(y)!=3900 or not torch.equal(physical,packet_ids(j,ids)):
        raise ValueError("Invalid observation order")
    teacher = parent(side).cuda()
    reader,_,transform,guard = first.frozen_reader(side)
    n = 32 if side=="lora" else 128
    clean = torch.cat([b.forward(reader,transform(v.cuda()),side)[0].cpu() for v in x.split(n)])
    parts = []
    for v in y.split(n):
        out = supervise(teacher,reader,transform,side,v.cuda())
        parts.append({k:t.cpu() for k,t in out.items()})
    data = {k:torch.cat([p[k] for p in parts]) for k in parts[0]}
    guard.end_reader(reader)
    if (len(clean)!=300 or not clean.isfinite().all()
            or not all(len(t)==3900 and t.isfinite().all() for t in data.values())):
        raise ValueError("Incomplete TWC3 features")
    with (ROOT/side/f"paired{j}.pt").open("xb") as f:
        torch.save(dict(side=side,shard=j,ids=physical,teacher="TWC3",data=data,clean=clean),f)
    print("SOURCE",side,j,3900,flush=True)


def source(side,j,ids):
    data = torch.load(str(ROOT/side/f"paired{j}.pt"),map_location="cpu",mmap=True,weights_only=True)
    if (data["side"]!=side or data["shard"]!=j or data["teacher"]!="TWC3"
            or not torch.equal(data["ids"],packet_ids(j,ids))):
        raise ValueError("Unexpected side, ancestor or packet order")
    return data


def fit(side,k,*,root=ROOT,factory=q.PeriodicStudent,recipe=q,signature=signature,
        validate=validate,with_modes=False,accumulate=None,
        parent_loader=parent,source_loader=source,full_teacher=False):
    start = time.monotonic()
    teacher = parent_loader(side)
    torch.manual_seed(SEED)
    gen = torch.Generator().manual_seed(SEED)
    if full_teacher:
        net = factory(k,b.N[side],teacher).cuda()
    else:
        prior = features.core(teacher).tc.prior
        net = (factory(k,b.N[side],prior) if with_modes else factory(k,prior.base)).cuda()
    reader,_,transform,guard = first.frozen_reader(side)
    aux = nn.Linear(64,128).cuda()
    early,late = recipe.groups(net)
    late.extend(aux.parameters())
    params = early+late
    opt = torch.optim.AdamW([dict(params=early,lr=.00010),dict(params=late,lr=.0004)],
                            weight_decay=.001,fused=True)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.000008)
    ids = bank.r.bank.ids_for(side)
    steps,history = 0,[]
    for ep in range(EPOCHS):
        sums = torch.zeros(len(recipe.NAMES),device="cuda")
        for j in torch.randperm(16,generator=gen).tolist():
            obj = source_loader(side,j,ids)
            for ix,pack in bank.batches(gen):
                data = {name:v[ix].cuda() for name,v in obj["data"].items()}
                data["clean_scores"] = obj["clean"][pack].cuda()
                if with_modes:
                    data["paired_iq"] = obj["data"]["y"][3600+pack].cuda()
                opt.zero_grad(set_to_none=True)
                args = (net,k,aux,data,reader,transform,side,(steps+1)/STEPS)
                if accumulate is None:
                    loss,log = recipe.objective(*args)
                    loss.backward()
                else:
                    loss,log = accumulate(*args)
                norm = nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
                if not log.isfinite().all():
                    raise FloatingPointError("Nonfinite periodic distillation")
                opt.step()
                schedule.step()
                sums += torch.cat((log,norm.view(1)))
                steps += 1
                if steps in (1,10) or steps%150==0:
                    print("FIT",side,k,steps,float(loss.detach()),round(time.monotonic()-start,2),flush=True)
            del obj
        history.append((sums/1200).tolist())
    guard.end_reader(reader)
    if steps!=STEPS or any(p.grad is not None for p in teacher.parameters()):
        raise ValueError("Incomplete schedule or teacher update")
    dest = root/side/k
    dest.mkdir()
    net.eval().requires_grad_(False).cpu()
    export(dest/"final.pt",net)
    meta = dict(**signature(side,k),**features.size(net),names=recipe.NAMES,history=history,
                trainable=sum(p.numel() for p in params),file_bytes=(dest/"final.pt").stat().st_size,
                fit_seconds=time.monotonic()-start,peak_MiB=torch.cuda.max_memory_allocated()//2**20)
    validate(side,k,meta)
    b.save(dest/"frozen.json",meta)
    print("FROZEN",side,k,steps,meta["parameters"],flush=True)


@torch.no_grad()
def predict(side,key,*,root=ROOT,loader=restore):
    dest = root/side/key
    student = loader(side,key).cuda()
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
        for j in range(16):
            add("fit","source"+str(j),["prepare-source"],[f"paired{j}.pt"])
        for k in q.KEYS:
            add("fit",k,["fit-source"+str(j) for j in range(16)],[k+"/frozen.json"])
            add("predict",k,["fit-"+k],[k+"/complete.json"])
            add("score",k,["predict-"+k],[k+"/paired.json"])
        add("score","pairs",["score-"+k for k in q.KEYS],["contrasts.json"])
    return rows


def required(stage,side):
    if stage=="prepare":
        return 11500 if side=="lora" else 3500
    if stage=="predict":
        return 4400 if side=="lora" else 3000
    reserved = b.read(ROOT/side/"source.json")["reserved_MiB"]
    return max(6800 if side=="lora" else 3500,int(reserved*1.15)+850)


def gpu_choices(job,running,*,budget=required,priority=None,other_queues=(),defer_pending=True):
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
    need = budget(stage,side)
    pending = []
    reserved = {}
    for queue in (priority,*other_queues):
        if queue is None or (queue.ROOT/'finished.json').exists():
            continue
        other = b.read(queue.ROOT/'state.json')
        for name,(pid,card) in other['running'].items():
            who,mode,_ = name.split('-',2)
            if card is not None:
                gap = max(0,queue.required(mode,who)-usage.get(pid,0))
                reserved[card] = reserved.get(card,0)+gap
        if not defer_pending:
            continue
        pending.extend(queue.required('fit',side) for side in b.SIDES
                       if any(k.startswith(side+'-fit-') for k in other['pending']))
    for idx,free,busy in query("gpu=index,memory.free,utilization.gpu"):
        card = int(idx)
        spare = int(free)-reserved.get(card,0)
        if pending and spare>=min(pending):
            continue
        count = 0
        for name,(proc,assigned,_,_) in running.items():
            if assigned==card:
                who,mode,_ = name.split("-",2)
                spare -= max(0,budget(mode,who)-usage.get(proc.pid,0))
                count += 1
        if spare>=need:
            choices.append((count,int(busy)//25,-spare,card))
    return [v[-1] for v in sorted(choices)]



if __name__=="__main__":
    if len(sys.argv)==1:
        dispatch(ROOT,tasks(),24,"twc_periodic_run.py","twc_periodic_run.py",set,gpu_choices)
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
                extract(side,int(key[6:]))
            elif mode=="fit":
                fit(side,key)
            elif mode=="predict":
                predict(side,key)
            else:
                raise ValueError("Unknown operation")
