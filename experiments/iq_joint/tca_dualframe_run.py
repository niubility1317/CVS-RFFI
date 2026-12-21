"""A second direct child of TCA6. No previous small student state is read."""
import sys
import time
import subprocess
import numpy as np
import torch
from torch import nn
import bindings as b
import tca_dualframe as q
import tca_compact_run as first
import dcr4_front_run as prev
import sfx5_mobile_run as bank
import sfx5_mobile as features
from fit import load,export,policy
from lcd6_shared_dispatch import dispatch
from frozen_guide_run import FrozenStudy
from lcf_prune_run import benchmark
from predict import decide
from panel import PANEL

ROOT=b.RUNS/"20261221-phase1-tca6-dualframe-wisig-lora-m24-r01"
SEED=2026122197
EPOCHS=3
STEPS=EPOCHS*1200


def signature(side,k):
    if side not in b.SIDES or k not in q.KEYS:
        raise ValueError("Wrong side or student")
    return dict(side=side,key=k,parent=str(prev.ROOTS["tc"]/side/"TCA6"/"final.pt"),parent_key="TCA6",
                recipe=list(q.CONFIG[k]),seed=SEED,steps=STEPS,packets=4800,source_observations=62400,
                U_label_reads=0,target_reads=0,f_updated=False)


def validate(side,k,obj):
    if (any(obj.get(t)!=v for t,v in signature(side,k).items())
            or obj["parameters"]!=837424 or obj["real_scalars"]!={"wisig":969584,"lora":985456}[side]):
        raise ValueError("Invalid student or lineage")


def restore(side,k):
    path=ROOT/side/k
    validate(side,k,b.read(path/"frozen.json"))
    return load(path/"final.pt",q.DualFrame(b.N[side],k)).eval().requires_grad_(False)


def packet_ids(j,assigned):
    a=j%8
    parts=bank.r.bank.pieces(assigned[a])
    return torch.cat([torch.tensor(parts[bank.r.bank.schedule(True,e,a)[0]].tolist(),dtype=torch.long)
                      for e in (2*(j//8),2*(j//8)+1)])


def source_waves(side,j,assigned):
    ix=j%8
    if j<8:
        old=bank.bank(side,j,assigned)
        return old["data"]["y"],old["x"],old["ids"]
    blocks=bank.r.bank.cache(side,ix,assigned[ix])
    rows=[bank.r.select_packets(blocks[bank.r.bank.schedule(True,e,ix)[0]],ix) for e in (2,3)]
    ids=torch.cat([r[2] for r in rows])
    if not torch.equal(ids,packet_ids(j,assigned)):
        raise ValueError("Wrong added packet order")
    y=torch.cat([r[0][start:start+900] for start in (0,900) for r in rows])
    x=torch.cat([r[1] for r in rows])
    return torch.cat((y,x)),x,ids


def prepare(side):
    ids=bank.r.bank.ids_for(side)
    full=torch.cat([packet_ids(j,ids) for j in range(16)])
    if full.unique().numel()!=4800 or full.min()<b.ROLES[side][0]:
        raise ValueError("Not distinct U packets")
    teacher=first.parent(side)
    reader,exact,transform,guard=first.frozen_reader(side)
    torch.manual_seed(SEED)
    model=q.DualFrame(b.N[side],q.KEYS[-1],teacher).cuda()
    aux=nn.Linear(64,128).cuda()
    validate(side,q.KEYS[-1],dict(**signature(side,q.KEYS[-1]),**features.size(model)))
    src,clean,row=source_waves(side,8,ids)
    ix,pack=next(bank.batches(torch.Generator().manual_seed(SEED)))
    y=src[ix].cuda()
    with torch.no_grad():
        target=first.supervise(teacher.cuda(),reader,transform,side,y)
        a,cm,info=model.observe(y)
        expected=model.details(y,a,cm,info)[0]
        torch.testing.assert_close(model(y[:1]),expected[:1],atol=.001,rtol=.001)
        decide(reader,exact(expected[:4]),side)
        scores=b.forward(reader,transform(clean[pack].cuda()),side)[0]
    data=dict(y=y,a=a,cm=cm,info=info,clean_scores=scores,**target)
    loss,log=q.objective(model,q.KEYS[-1],aux,data,reader,transform,side)
    loss.backward()
    norm=nn.utils.clip_grad_norm_(list(model.parameters())+list(aux.parameters()),1.,error_if_nonfinite=True)
    if not log.isfinite().all() or norm<=0 or any(p.grad is not None for p in teacher.parameters()):
        raise ValueError("Invalid alignment gradients")
    guard.end_reader(reader)
    print("REAL_CHECKPOINT_NO_QUERY_PASS",side,features.size(model),float(norm),flush=True)
    b.save(ROOT/side/"source.json",dict(side=side,teacher=signature(side,q.KEYS[0])["parent"],
           packets=4800,source_observations=62400,target_reads=0,U_label_reads=0))


@torch.no_grad()
def extract(side,j):
    ids=bank.r.bank.ids_for(side)
    y,x,physical=source_waves(side,j,ids)
    if len(y)!=3900 or not torch.equal(physical,packet_ids(j,ids)):
        raise ValueError("Invalid observation order")
    teacher=first.parent(side)
    model=q.DualFrame(b.N[side],q.KEYS[0],teacher).cuda()
    n=32 if side=="lora" else 128
    if j<8:
        old=first.source(side,j,ids)
        data=dict(old["data"])
        clean=old["clean"]
    else:
        teacher.cuda()
        reader,_,transform,guard=first.frozen_reader(side)
        clean=torch.cat([b.forward(reader,transform(v.cuda()),side)[0].cpu() for v in x.split(n)])
        parts=[]
        for v in y.split(n):
            result=first.supervise(teacher,reader,transform,side,v.cuda())
            parts.append({k:t.cpu() for k,t in result.items()})
        data={k:torch.cat([p[k] for p in parts]) for k in parts[0]}
        guard.end_reader(reader)
    obs=[tuple(t.cpu() for t in model.observe(v.cuda())) for v in y.split(n)]
    a,cm,info=[torch.cat(t) for t in zip(*obs,strict=True)]
    data.update(a=a,cm=cm,info=info,y=y)
    if (len(clean)!=300 or not clean.isfinite().all() or
            not all(len(t)==3900 and t.isfinite().all() for t in data.values())):
        raise ValueError("Invalid teacher or coordinate cache")
    with (ROOT/side/f"paired{j}.pt").open("xb") as f:
        torch.save(dict(side=side,shard=j,ids=physical,teacher="TCA6",data=data,clean=clean),f)
    print("SOURCE",side,j,3900,flush=True)


def source(side,j,ids):
    data=torch.load(str(ROOT/side/f"paired{j}.pt"),map_location="cpu",mmap=True,weights_only=True)
    if (data["side"]!=side or data["shard"]!=j or data["teacher"]!="TCA6"
            or not torch.equal(data["ids"],packet_ids(j,ids))):
        raise ValueError("Unexpected side, ancestor or packet order")
    return data


def fit(side,k):
    start=time.monotonic()
    torch.manual_seed(SEED)
    gen=torch.Generator().manual_seed(SEED)
    net=q.DualFrame(b.N[side],k,first.parent(side)).cuda()
    reader,_,transform,guard=first.frozen_reader(side)
    aux=nn.Linear(64,128).cuda()
    params=[p for p in net.parameters() if p.requires_grad]+list(aux.parameters())
    opt=torch.optim.AdamW(params,lr=.0005,weight_decay=.001,fused=True)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.00001)
    ids=bank.r.bank.ids_for(side)
    steps,history=0,[]
    for ep in range(EPOCHS):
        sums=torch.zeros(len(q.NAMES),device="cuda")
        for j in torch.randperm(16,generator=gen).tolist():
            obj=source(side,j,ids)
            for ix,pack in bank.batches(gen):
                data={k0:v[ix].cuda() for k0,v in obj["data"].items()}
                data["clean_scores"]=obj["clean"][pack].cuda()
                opt.zero_grad(set_to_none=True)
                loss,log=q.objective(net,k,aux,data,reader,transform,side)
                loss.backward()
                norm=nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
                if not log.isfinite().all():
                    raise FloatingPointError("Nonfinite dual-frame loss")
                opt.step()
                schedule.step()
                sums+=torch.cat((log,norm.view(1)))
                steps+=1
                if steps in (1,10) or steps%150==0:
                    print("FIT",side,k,steps,float(loss.detach()),round(time.monotonic()-start,2),flush=True)
            del obj
        history.append((sums/1200).tolist())
    guard.end_reader(reader)
    if steps!=STEPS:
        raise ValueError("Incomplete schedule")
    dest=ROOT/side/k
    dest.mkdir()
    net.eval().requires_grad_(False).cpu()
    export(dest/"final.pt",net)
    meta=dict(**signature(side,k),**features.size(net),names=q.NAMES,history=history,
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
    return 6900 if side=="lora" else 3000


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
        dispatch(ROOT,tasks(),24,"tca_dualframe_run.py","tca_dualframe_run.py",set,gpu_choices)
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
