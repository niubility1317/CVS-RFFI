"""Distill the same qualified intermediate on both sides; test all compact students."""
import sys
import time

import torch
from torch import nn

import bindings as b
import btl1_residual as q
import bridge_student_capacity as concurrent
import rca5_gain_bridge_run as routine
import shutil
import btf23_factor_run as teacher_run
import twc_periodic_run as bank
from fit import load,policy
from lcd6_shared_dispatch import dispatch
from sfx5_mobile import size

ROOT = b.RUNS/"20261222-phase1-btl1-residual-wisig-lora-m48-r01"
SEED,STEPS = bank.SEED,bank.STEPS
COUNTS = (467835,558715)


def signature(side,k):
    if side not in b.SIDES or k not in q.KEYS:
        raise ValueError("Wrong side or final student")
    return dict(side=side,key=k,parent=str(teacher_run.ROOT/side/q.PARENT/"final.pt"),
                parent_key=q.PARENT,recipe=list(q.CONFIG[k]),microbatches=2,seed=SEED,steps=STEPS,
                packets=4800,source_observations=62400,
                U_label_reads=0,target_reads=0,f_updated=False)


def validate(side,k,obj):
    expected = signature(side,k)
    count = COUNTS[int(q.CONFIG[k][0])]
    if (any(obj.get(t)!=v for t,v in expected.items()) or obj["parameters"]!=count
            or not 0<count<=obj["real_scalars"]<1000000):
        raise ValueError("Wrong teacher, student, budget or parameter count")


def parent(side):
    model = teacher_run.restore(side,q.PARENT)
    if size(model)["parameters"]!=8876052 or any(p.requires_grad for p in model.parameters()):
        raise ValueError("Incorrect second intermediate teacher")
    return model


def restore(side,k):
    p = ROOT/side/k
    info = b.read(p/"frozen.json")
    validate(side,k,info)
    net = load(p/"final.pt",q.Student(k,b.N[side])).eval().requires_grad_(False)
    if any(info[t]!=v for t,v in size(net).items()):
        raise ValueError("Incorrect compact export")
    return net


@torch.no_grad()
def supervise(teacher,reader,transform,side,y):
    # All references are calculated by the selected intermediate, including
    # the final folded action and the physically pruned temporal field.
    initial,_,logit,_ = teacher.prior.base.parts(y,"context")
    d = teacher.prefix(y)
    final,before,hidden = teacher.finish(y,d)
    score,feature = b.forward(reader,transform(final),side)
    h = torch.cat((hidden.reshape(len(y),16,-1,64).mean(2),
                   d["features"].reshape(len(y),16,64,2).mean(3)),2)
    return dict(initial=initial,logit=logit,observation=d["base"],anchor=d[teacher.cut],
                tc=d["tc"],final=final,features=h,
                teacher_scores=score,teacher_feature=feature.flatten(1))


def prepare(side):
    ids = bank.bank.r.bank.ids_for(side)
    physical = torch.cat([bank.packet_ids(j,ids) for j in range(16)])
    if physical.unique().numel()!=4800 or physical.min()<b.ROLES[side][0]:
        raise ValueError("Wrong physical U packets")
    src,clean,_ = bank.source_waves(side,8,ids)
    ix,pack = next(bank.bank.batches(torch.Generator().manual_seed(SEED)))
    y = src[ix].cuda()
    teacher = parent(side)
    k = "BLR22"
    torch.manual_seed(SEED)
    model = q.Student(k,b.N[side],teacher).cuda()
    reader,exact,transform,guard = bank.first.frozen_reader(side)
    teacher.cuda()
    aux = nn.Linear(64,128).cuda()
    early,late = q.groups(model)
    validate(side,k,dict(**signature(side,k),**size(model)))
    if any(t.endswith(".codes") for t in model.state_dict()):
        raise ValueError("Weight indices not allowed")
    with torch.no_grad():
        data = dict(y=y,**supervise(teacher,reader,transform,side,y))
        torch.testing.assert_close(data["final"][:2],teacher(y[:2]),atol=.001,rtol=.001)
        data["clean_scores"] = b.forward(reader,transform(clean[pack].cuda()),side)[0]
        z = model(y[:4])
        torch.testing.assert_close(z[:1],model(y[:1]),atol=.001,rtol=.001)
        bank.decide(reader,exact(z),side)
    value,log = q.accumulate(model,k,aux,data,reader,transform,side,1.)
    params = early+late+list(aux.parameters())
    norm = nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
    if (not log.isfinite().all() or norm<=0 or any(p.grad is None for p in params)
            or any(p.grad is not None for p in teacher.parameters())):
        raise ValueError("Bad teacher or gradients")
    guard.end_reader(reader)
    print("REAL_CHECKPOINT_NO_QUERY_PASS",side,q.PARENT,size(model),float(norm),flush=True)
    b.save(ROOT/side/"source.json",dict(side=side,teacher=signature(side,k)["parent"],
           packets=4800,source_observations=62400,U_label_reads=0,target_reads=0,
           retained=model.core.retained,reserved_MiB=torch.cuda.max_memory_reserved()//2**20))


@torch.no_grad()
def extract(side,j,*,root=ROOT):
    ids = bank.bank.r.bank.ids_for(side)
    y,x,physical = bank.source_waves(side,j,ids)
    if len(y)!=3900 or not torch.equal(physical,bank.packet_ids(j,ids)):
        raise ValueError("Invalid source observation order")
    teacher = parent(side).cuda()
    reader,_,transform,guard = bank.first.frozen_reader(side)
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
        raise ValueError("Incomplete intermediate teacher targets")
    with (root/side/f"paired{j}.pt").open("xb") as f:
        torch.save(dict(side=side,shard=j,ids=physical,teacher=signature(side,q.KEYS[0])["parent"],
                        data=dict(y=y,**data),clean=clean),f)
    print("SOURCE",side,j,len(y),flush=True)


def source(side,j,ids,*,root=ROOT):
    item = torch.load(str(root/side/f"paired{j}.pt"),map_location="cpu",weights_only=True,mmap=True)
    if (item["side"]!=side or item["shard"]!=j or item["teacher"]!=signature(side,q.KEYS[0])["parent"]
            or not torch.equal(item["ids"],bank.packet_ids(j,ids))):
        raise ValueError("Wrong intermediate teacher cache or source assignments")
    return item


def fit(side,group):
    keys = q.group_keys(group)
    key = keys[1]
    bank.fit(side,key,root=ROOT,factory=q.Student,recipe=q,signature=signature,validate=validate,
             parent_loader=parent,source_loader=source,full_teacher=True,accumulate=q.accumulate)
    folder = ROOT/side/key
    origin = b.read(folder/"frozen.json")
    for k in (keys[0],keys[2]):
        out = ROOT/side/k
        out.mkdir()
        shutil.copyfile(folder/"final.pt",out/"final.pt")
        info = dict(origin,key=k,recipe=list(q.CONFIG[k]),fitted_key=key,new_steps=0,
                    original_fit_seconds=origin["fit_seconds"],fit_seconds=0.)
        if info["file_bytes"]!=(out/"final.pt").stat().st_size:
            raise ValueError("Incomplete derived gain export")
        validate(side,k,info)
        b.save(out/"frozen.json",info)
        print("FROZEN",side,k,"shared",key,info["parameters"],flush=True)


def tasks():
    rows = []
    for side in ("lora","wisig"):
        def add(mode,k,deps,files):
            rows.append((side+"-"+mode+"-"+k,mode,[mode,side,k],
                         [side+"-"+d for d in deps],[ROOT/side/f for f in files]))
        add("prepare","source",[],["source.json"])
        for j in range(16):
            add("fit","source"+str(j),["prepare-source"],[f"paired{j}.pt"])
        for j in range(8):
            keys = q.group_keys(j)
            suffix = "G"+str(j)
            add("fit",suffix,["fit-source"+str(i) for i in range(16)],[k+"/frozen.json" for k in keys])
            add("predict",suffix,["fit-"+suffix],[k+"/complete.json" for k in keys])
            for k in keys:
                add("score",k,["predict-"+suffix],[k+"/paired.json"])
        add("score","pairs",["score-"+k for k in q.KEYS],["contrasts.json"])
    return rows


def required(stage,side):
    if stage=="prepare":
        return 8800 if side=="lora" else 2750
    if stage=="predict":
        return 5100 if side=="lora" else 2700
    peak = b.read(ROOT/side/"source.json")["reserved_MiB"]
    return max(8050 if side=="lora" else 2400,int(peak*1.12)+1550)


class Capacity:
    def __init__(self):
        self.since = {}

    def __call__(self,job,running):
        _,stage,(_,side,_),_,_ = job
        choices = bank.gpu_choices(job,running,budget=required,priority=concurrent,defer_pending=False)
        now = time.monotonic()
        key = (stage,side)
        last = self.since.get(key,{})
        self.since[key] = {g:last.get(g,now) for g in choices}
        return [g for g in choices if now-self.since[key][g]>=30]


if __name__=="__main__":
    if len(sys.argv)==1:
        dispatch(ROOT,tasks(),48,"btl1_residual_run.py","btl1_residual_run.py",set,Capacity())
    else:
        policy()
        mode,side,key = sys.argv[1:]
        if side not in b.SIDES:
            raise ValueError("Wrong dataset")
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
                fit(side,int(key[1:]))
            elif mode=="predict":
                routine.predict(side,int(key[1:]),root=ROOT,recipe=q,loader=restore,shared=q.grouped)
            else:
                raise ValueError("Unknown operation")
