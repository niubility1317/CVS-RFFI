"""PAGR v1.0 direct teacher comparison. One immutable root, one fit per group."""
import sys
import time
from functools import partial
import numpy as np
import torch
from torch import nn

import bindings as b
import dcr4_rank_run as rank
import lcf_prune_run as original
import sfx5_asym_run as shared
import twc_periodic_run as bank
import pagr_direct as q
from fit import load, export, policy
from frozen_guide_run import FrozenStudy
from lcd6_shared_dispatch import dispatch
from lcf_prune_run import benchmark
from panel import PANEL
from predict import decide
from sfx5_mobile import size, rms

ROOT = b.RUNS/"20261222-phase1-pagr-direct-wisig-lora-m144-r01"
BAG = b.RUNS/"20261222-phase1-btl1-adaptive-wisig-lora-m48-r02"
PARENTS = {"LCF1": b.RUNS/original.old.RUN, "SFX5": shared.r.ROOT, "RCA5": rank.ROOT}
COUNTS = {"LCF1": 28894871, "SFX5": 14104000, "RCA5": 12565827}
SEED, STEPS = bank.SEED, bank.STEPS


def teacher_path(side, name):
    return PARENTS[name]/side/name/"final.pt"


def parent(side, *, name):
    if name == "LCF1":
        net = original.parent(side)
    elif name == "SFX5":
        net = shared.parent(side)
    elif name == "RCA5":
        net = rank.restore(side, name, "ECA3")
    else:
        raise ValueError(name)
    if size(net)["parameters"] != COUNTS[name] or any(p.requires_grad for p in net.parameters()):
        raise ValueError("Wrong direct teacher")
    return net


def signature(side, k):
    if side not in b.SIDES:
        raise ValueError(side)
    center = q.CONFIG[k][0] if k in q.CONFIG else k
    name, style = q.FITS[center]
    return dict(side=side, key=k, center=center, parent=str(teacher_path(side,name)), parent_key=name,
                style=style, recipe=list(q.CONFIG[k]) if k in q.CONFIG else [name,style],
                seed=SEED, steps=STEPS, microbatches=2, packets=4800, source_observations=62400,
                cumulative_steps=q.UPSTREAM[name]+STEPS, U_label_reads=0, target_reads=0, f_updated=False)


def validate(side, k, meta):
    expected = signature(side,k)
    if k in q.CONFIG:
        expected.update(parameters=559019, new_steps=0, calibration_count=62400,
                        frozen_fit=str(ROOT/side/expected["center"]/"final.pt"))
    else:
        expected["parameters"] = 558715
    if (any(meta.get(t)!=v for t,v in expected.items())
            or meta["real_scalars"] != (711179 if side=="wisig" else 727595)-(0 if k in q.CONFIG else 304)):
        raise ValueError("Wrong direct fit, same-side provenance or deployment state")


def restore(side,k,*,root=ROOT):
    d = root/side/k
    info = b.read(d/"frozen.json")
    validate(side,k,info)
    if info["file_bytes"]!=(d/"final.pt").stat().st_size:
        raise ValueError("Incomplete direct export")
    model = q.Direct(k,b.N[side]) if k in q.CONFIG else q.base.Student("BLR22",b.N[side])
    net = load(d/"final.pt",model).eval().requires_grad_(False)
    if any(info[t]!=v for t,v in size(net).items()):
        raise ValueError("Wrong parameter count")
    return net


def physical(side):
    ids = bank.bank.r.bank.ids_for(side)
    full = torch.cat([bank.packet_ids(j,ids) for j in range(16)])
    if full.unique().numel()!=4800 or full.min()<b.ROLES[side][0] or full.max()>=sum(b.ROLES[side]):
        raise ValueError("Incorrect source U assignment")
    return ids


def inputs(side,j,ids):
    # Use raw R148 only. Even for the first eight shards, never import SFX5 supervision.
    y,x,physical_ids = bank.bank.draw(side,j,ids) if j<8 else bank.source_waves(side,j,ids)
    if len(y)!=3900 or len(x)!=300 or not torch.equal(physical_ids,bank.packet_ids(j,ids)):
        raise ValueError("Source cache order mismatch")
    return y,x,physical_ids


@torch.no_grad()
def supervise(net,name,y,reader,transform,side):
    data = q.targets(net,name,y)
    scores,h = b.forward(reader,transform(data["final"]),side)
    return dict(**data,teacher_scores=scores,teacher_feature=h.flatten(1))


def prepare(side):
    ids = physical(side)
    src,clean,_ = inputs(side,8,ids)
    ix,pack = next(bank.bank.batches(torch.Generator().manual_seed(SEED)))
    reader,exact,transform,guard = bank.first.frozen_reader(side)
    y = src[ix].cuda()
    for i,name in enumerate(q.TEACHERS):
        teacher = parent(side,name=name)
        center = "C"+str(9+i)
        torch.manual_seed(SEED)
        net = q.student(center,b.N[side],teacher).cuda()
        validate(side,center,dict(**signature(side,center),**size(net)))
        with torch.no_grad():
            teacher.cuda()
            data = dict(y=y,**supervise(teacher,name,y,reader,transform,side))
            torch.testing.assert_close(data["final"][:2],teacher(y[:2]),atol=.001,rtol=.001)
            data["clean_scores"] = b.forward(reader,transform(clean[pack].cuda()),side)[0]
            keys = q.group_keys(i+9)
            models = {k:q.Direct(k,b.N[side]).cuda() for k in keys}
            for k,m in models.items():
                m.core.load_state_dict(net.core.state_dict(),strict=True)
                m.adjust.weight.normal_(std=.01)
            outputs = q.grouped(models,y[:3])
            for k,m in models.items():
                torch.testing.assert_close(outputs[k][:1],m(y[:1]),atol=.001,rtol=.001)
            decide(reader,exact(outputs[keys[0]]),side)
            del models,outputs,m
        teacher.cpu()
        aux = nn.Linear(64,128).cuda()
        early,late = q.groups(net)
        _,log = q.accumulate(net,center,aux,data,reader,transform,side,1.)
        params = early+late+list(aux.parameters())
        norm = nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        if not log.isfinite().all() or norm<=0 or any(p.grad is None for p in params):
            raise ValueError("Missing direct gradients")
        del data,net,teacher,params,early,late,aux
        torch.cuda.empty_cache()
        print("REAL_CHECKPOINT_NO_QUERY_PASS",side,name,float(norm),flush=True)
    guard.end_reader(reader)
    b.save(ROOT/side/"source.json",dict(side=side,teachers={n:str(teacher_path(side,n)) for n in q.TEACHERS},
           packets=4800,source_observations=62400,U_label_reads=0,target_reads=0,
           reserved_MiB=torch.cuda.max_memory_reserved()//2**20))


@torch.no_grad()
def extract(side,name,j,*,root=ROOT):
    ids = physical(side)
    y,x,assigned = inputs(side,j,ids)
    teacher = parent(side,name=name).cuda()
    reader,_,transform,guard = bank.first.frozen_reader(side)
    step = 24 if side=="lora" else 128
    clean = torch.cat([b.forward(reader,transform(v.cuda()),side)[0].cpu() for v in x.split(step)])
    parts = []
    for v in y.split(step):
        item = supervise(teacher,name,v.cuda(),reader,transform,side)
        parts.append({k:t.cpu() for k,t in item.items()})
    data = {k:torch.cat([p[k] for p in parts]) for k in parts[0]}
    guard.end_reader(reader)
    if not clean.isfinite().all() or not all(len(v)==3900 and v.isfinite().all() for v in data.values()):
        raise ValueError("Incomplete source supervision")
    with (root/side/f"{name}_{j}.pt").open("xb") as f:
        torch.save(dict(side=side,shard=j,teacher=str(teacher_path(side,name)),ids=assigned,
                        data=dict(y=y,**data),clean=clean),f)
    print("SOURCE",side,name,j,len(y),flush=True)


def source(side,j,ids,*,name,root=ROOT):
    item = torch.load(str(root/side/f"{name}_{j}.pt"),map_location="cpu",weights_only=True,mmap=True)
    if (item["side"]!=side or item["shard"]!=j or item["teacher"]!=str(teacher_path(side,name))
            or not torch.equal(item["ids"],bank.packet_ids(j,ids))):
        raise ValueError("Incorrect direct teacher cache")
    return item


def fit(side,center,*,root=ROOT,cache=ROOT):
    name = q.FITS[center][0]
    bank.fit(side,center,root=root,factory=q.student,recipe=q,signature=signature,validate=validate,
             parent_loader=partial(parent,name=name),source_loader=partial(source,name=name,root=cache),
             full_teacher=True,accumulate=q.accumulate)


@torch.no_grad()
def calibrate(side,center,*,root=ROOT,cache=ROOT):
    name = q.FITS[center][0]
    ids = physical(side)
    net = restore(side,center,root=root).cuda()
    def batches():
        step = 32 if side=="lora" else 128
        for j in range(16):
            data = source(side,j,ids,name=name,root=cache)["data"]
            for i in range(0,3900,step):
                yield data["y"][i:i+step].cuda(),data["final"][i:i+step].cuda()
            print("CALIBRATE",side,center,j+1,flush=True)
    start = time.monotonic()
    coeff,count = q.adaptive.fit(net,batches())
    seconds = time.monotonic()-start
    if count != 62400:
        raise ValueError("Incomplete direct source calibration")
    return net.cpu(),coeff,count,seconds


@torch.no_grad()
def freeze(side,group):
    keys = q.group_keys(group)
    center = q.CONFIG[keys[0]][0]
    net,coeff,count,seconds = calibrate(side,center)
    path = ROOT/side/center
    old = b.read(path/"frozen.json")
    for k in keys:
        model = q.Direct(k,b.N[side])
        model.core.load_state_dict(net.core.state_dict(),strict=True)
        model.adjust.weight.copy_(coeff[:,:-1])
        model.adjust.bias.copy_(coeff[:,-1])
        dest = ROOT/side/k
        dest.mkdir()
        export(dest/"final.pt",model)
        meta = dict(old)
        meta.update(signature(side,k))
        meta.update(**size(model),file_bytes=(dest/"final.pt").stat().st_size,
                    frozen_fit=str(path/"final.pt"),new_steps=0,calibration_count=count,
                    calibration_seconds=seconds,original_fit_seconds=old["fit_seconds"],fit_seconds=0.)
        validate(side,k,meta)
        b.save(dest/"frozen.json",meta)
        print("FROZEN",k,side,count,flush=True)


def bag_reference(side):
    path = BAG/side/"BAG42"
    info = b.read(path/"frozen.json")
    if (info["side"]!=side or info["key"]!="BAG42" or info["recipe"]!=["BLR22",1.,1.4,.5]
            or info["parameters"]!=559019 or info["target_reads"] or info["U_label_reads"]):
        raise ValueError("Wrong BAG42 baseline")
    return load(path/"final.pt",q.adaptive.Adaptive("BAG42",b.N[side])).eval().requires_grad_(False)


@torch.no_grad()
def predict(side,group,*,root=ROOT,recipe=q,loader=restore):
    keys = recipe.group_keys(group)
    students = {k:loader(side,k).cuda() for k in keys}
    def evaluate(y):
        return recipe.grouped(students,y)
    reference = bag_reference(side).cuda()
    ref,exact,_ = b.get_reader(side)
    guard = FrozenStudy("FG04")
    guard.begin_reader(ref)
    view = np.load(b.source_parent(side)/"R0"/(b.VIEWS[1]+".npy"),mmap_mode="r",allow_pickle=False)
    source = b.tensor(view[:36,0])
    models = {"BAG42":reference,**students}
    measured = benchmark(models,source,exact,ref,side)
    replay = evaluate(source[:8])
    for k in keys:
        torch.testing.assert_close(students[k](source[:8]),replay[k],atol=.0001,rtol=.0001)
        sub = {tag:measured[tag] for tag in ("BAG42",k)}
        b.save(root/side/k/"cost.json",dict(gpu=torch.cuda.get_device_name(),measurements=sub,
               warmup=4,n=32,peak_MiB=torch.cuda.max_memory_allocated()//2**20))

    del reference,models
    guard.end_reader(ref)
    data = {k:{} for k in keys}
    start = time.monotonic()
    batch = 24 if side=="lora" else 256
    for name,view,x,ids in b.observed(side,panel=True):
        records = {k:[] for k in keys}
        for i in range(0,len(x),batch):
            y = b.tensor(x[i:i+batch])
            raw = decide(ref,exact(y),side)
            for k,z in evaluate(y).items():
                restored = decide(ref,exact(z),side)
                delta = (z-y).abs().square().mean(1).sqrt()/rms(y).flatten()
                records[k].append(torch.stack((raw,restored,delta),1).cpu())
        for k in keys:
            data[k][name+"__"+view] = np.asarray(torch.cat(records[k]).tolist(),dtype=np.float32)
            if view=="clean":
                data[k][name+"__ids"] = ids
        print("PREDICT",side,group,name,view,len(x),round(time.monotonic()-start,2),flush=True)
    guard.end_reader(ref)
    elapsed = time.monotonic()-start
    for k in keys:
        dest = root/side/k
        with (dest/"predictions.npz").open("xb") as stream:
            np.savez_compressed(stream,**data[k])
        b.save(dest/"complete.json",dict(side=side,arm=k,views=list(b.VIEWS),modes=["raw","restored"],
               panel=PANEL,truth_read=False,group=group,seconds=elapsed))
        print("PREDICTIONS_FROZEN",side,k,flush=True)


def score_one(side,key,*,root=ROOT,keys=q.KEYS):
    from score_lcd6_shared import HISTORY, validate as verify, load as truth, score, compare
    if key not in keys:
        raise ValueError("Unknown direct model")
    sys.path.insert(0,str(b.SIM))
    from experiments.pamf_lora_main.data import TARGET
    groups = b.SPLITS if side=="wisig" else dict.fromkeys(TARGET,2000)
    archive = HISTORY/"official-target.zip" if side=="lora" else None
    d = root/side/key
    a,ids = verify(d,side,key,groups)
    base,order = verify(BAG/side/"BAG42",side,"BAG42",groups)
    if (not np.array_equal(a[:,:,0],base[:,:,0])
            or any(not np.array_equal(ids[g],order[g]) for g in groups)):
        raise ValueError("Physical ordering or frozen reader differs from BAG42")
    _,labels,strata = truth(d,side,key,archive)
    if int((base[1:,:,1]==labels).sum()) != {"wisig":158926,"lora":28279}[side]:
        raise ValueError("BAG42 six-view baseline changed")
    score(d,side,key,archive)
    b.save(d/"paired.json",compare(a,base,labels,strata["rx"]))


def tasks():
    rows = []
    def add(side,stage,key,deps,outputs):
        name = side+"-"+stage+"-"+key
        rows.append((name,stage,[stage,side,key],[side+"-"+d for d in deps],
                     [ROOT/side/p for p in outputs]))
    for side in b.SIDES:
        add(side,"prepare","source",[],["source.json"])
    for group, (center,(name,_)) in enumerate(q.FITS.items()):
        suffix = "G"+str(group)
        keys = q.group_keys(group)
        for side in ("lora","wisig"):
            add(side,"fit",center,["fit-"+name+"_"+str(j) for j in range(16)],
                [center+"/frozen.json"])
            add(side,"fit",suffix,["fit-"+center],[k+"/frozen.json" for k in keys])
            add(side,"predict",suffix,["fit-"+suffix],[k+"/complete.json" for k in keys])
            for k in keys:
                add(side,"score",k,["predict-"+suffix],[k+"/paired.json"])
    for j in range(16):
        for name in q.TEACHERS:
            for side in ("lora","wisig"):
                stem = name+"_"+str(j)
                add(side,"fit",stem,["prepare-source"],[stem+".pt"])
    return rows


def required(stage,side):
    if stage=="prepare":
        return 8500 if side=="lora" else 3200
    if stage=="predict":
        return 5200 if side=="lora" else 3200
    peak = b.read(ROOT/side/"source.json")["reserved_MiB"]
    return max(7050 if side=="lora" else 2300,int(peak*1.08)+1250)


class Capacity:
    def __init__(self):
        self.since = {}

    def __call__(self,job,running):
        _,stage,(_,side,_),_,_ = job
        choices = bank.gpu_choices(job,running,budget=required)
        now = time.monotonic()
        key = (stage,side)
        last = self.since.get(key,{})
        self.since[key] = {g:last.get(g,now) for g in choices}
        return [g for g in choices if now-self.since[key][g]>=30]


if __name__=="__main__":
    if len(sys.argv)==1:
        dispatch(ROOT,tasks(),2*len(q.KEYS),"pagr_direct_run.py","pagr_direct_run.py",set,Capacity())
    else:
        policy()
        mode,side,key = sys.argv[1:]
        if side not in b.SIDES:
            raise ValueError("Wrong dataset")
        if mode=="score":
            score_one(side,key)
        else:
            if side=="wisig":
                import rx_run
                rx_run.bind()
            if mode=="prepare":
                prepare(side)
            elif mode=="fit" and "_" in key:
                name,j = key.split("_")
                extract(side,name,int(j))
            elif mode=="fit" and key in q.FITS:
                fit(side,key)
            elif mode=="fit" and key.startswith("G"):
                freeze(side,int(key[1:]))
            elif mode=="predict":
                predict(side,int(key[1:]))
            else:
                raise ValueError("Unknown phase")
