"""Fit packet-dependent corrections of the eight original BTL1 compact models."""
import shutil
import time
import sys

import numpy as np
import torch

import bindings as b
import btl1_residual_run as prior
import btl1_adaptive as q
import rca5_gain_bridge_run as routine
from fit import load,policy,export
from frozen_guide_run import FrozenStudy
from lcd6_shared_dispatch import dispatch
from predict import decide
from sfx5_mobile import size

ORIGINAL = b.RUNS/"20261222-phase1-btl1-adaptive-wisig-lora-m48-r01"
ROOT = b.RUNS/"20261222-phase1-btl1-adaptive-wisig-lora-m48-r02"


def inherited(side,k):
    if side not in b.SIDES or k not in q.KEYS:
        raise ValueError("Wrong side or gain setting")
    key = q.CONFIG[k][0]
    source = prior.ROOT/side/key
    meta = b.read(source/"frozen.json")
    prior.validate(side,key,meta)
    if meta["recipe"][-1]!=1. or meta["file_bytes"]!=(source/"final.pt").stat().st_size:
        raise ValueError("Original center fit not complete")
    return source,meta


def validate(side,k,obj):
    source,old = inherited(side,k)
    for name in ("side","parent","parent_key","seed","steps","packets","source_observations",
                 "U_label_reads","target_reads","f_updated"):
        if obj[name]!=old[name]:
            raise ValueError("Incorrect source fit")
    extra = q.BASIS*(q.FEATURES+1)
    if (obj["parameters"]!=old["parameters"]+extra or obj["real_scalars"]!=old["real_scalars"]+extra
            or not obj["parameters"]<=obj["real_scalars"]<1000000 or obj["calibration_count"]!=62400
            or obj["key"]!=k or obj["recipe"]!=list(q.CONFIG[k]) or obj["new_steps"]!=0
            or obj["frozen_fit"]!=str(source/"final.pt")):
        raise ValueError("Wrong gain or center path")


def restore(side,k):
    path = ROOT/side/k
    meta = b.read(path/"frozen.json")
    validate(side,k,meta)
    if meta["file_bytes"]!=(path/"final.pt").stat().st_size:
        raise ValueError("Incomplete copy")
    model = load(path/"final.pt",q.Adaptive(k,b.N[side])).eval().requires_grad_(False)
    if any(meta[t]!=v for t,v in size(model).items()):
        raise ValueError("Wrong deployed size")
    return model


@torch.no_grad()
def prepare(side):
    reader,exact,_ = b.get_reader(side)
    guard = FrozenStudy("FG04")
    guard.begin_reader(reader)
    raw = np.load(b.source_parent(side)/"R0"/(b.VIEWS[1]+".npy"),mmap_mode="r",allow_pickle=False)
    y = b.tensor(raw[:4,0])
    for group in (0,7):
        keys = q.group_keys(group)
        center = q.CONFIG[keys[0]][0]
        teacher = prior.restore(side,center).cuda()
        models = {k:q.Adaptive(k,b.N[side]).cuda().eval() for k in keys}
        ids = prior.bank.bank.r.bank.ids_for(side)
        src = prior.source(side,0,ids)["data"]
        fit,_ = q.fit(teacher,[(src["y"][:16].cuda(),src["final"][:16].cuda())])
        for m in models.values():
            m.core.load_state_dict(teacher.core.state_dict(),strict=True)
            m.adjust.weight.copy_(fit[:,:-1])
            m.adjust.bias.copy_(fit[:,-1])
        results = q.grouped(models,y)
        one = models[keys[0]]
        pieces = q.packet(one,y)
        torch.testing.assert_close(pieces[0],teacher(y),atol=.0001,rtol=.0001)
        for k,m in models.items():
            torch.testing.assert_close(m(y),results[k],atol=.0001,rtol=.0001)
            torch.testing.assert_close(m(y[:1]),results[k][:1],atol=.001,rtol=.001)
            decide(reader,exact(results[k]),side)
    guard.end_reader(reader)
    print("REAL_CHECKPOINT_NO_QUERY_PASS",side,flush=True)
    b.save(ROOT/side/"source.json",dict(side=side,source_fits=[str(inherited(side,k)[0])
           for k in q.KEYS[::6]],target_reads=0,U_label_reads=0,new_steps=0))


def source_batches(side,*,source_loader=prior.source):
    if side=="wisig":
        import rx_run
        rx_run.bind()
    ids = prior.bank.bank.r.bank.ids_for(side)
    assigned = torch.cat([prior.bank.packet_ids(j,ids) for j in range(16)])
    if assigned.unique().numel()!=4800 or assigned.min()<b.ROLES[side][0]:
        raise ValueError("Source U assignment mismatch")
    step = 32 if side=="lora" else 128
    for j in range(16):
        data = source_loader(side,j,ids)["data"]
        if len(data["y"])!=3900 or data["y"].shape!=data["final"].shape:
            raise ValueError("Incomplete BTL1 observations")
        for i in range(0,3900,step):
            yield data["y"][i:i+step].cuda(),data["final"][i:i+step].cuda()
        print("CALIBRATE",side,j+1,flush=True)


@torch.no_grad()
def freeze(side,group):
    keys = q.group_keys(group)
    center = q.CONFIG[keys[0]][0]
    student = prior.restore(side,center).cuda()
    start = time.monotonic()
    matrix,count = q.fit(student,source_batches(side))
    elapsed = time.monotonic()-start
    student.cpu()
    for k in keys:
        source,meta = inherited(side,k)
        net = q.Adaptive(k,b.N[side])
        net.core.load_state_dict(student.core.state_dict(),strict=True)
        net.adjust.weight.copy_(matrix[:,:-1])
        net.adjust.bias.copy_(matrix[:,-1])
        dest = ROOT/side/k
        dest.mkdir()
        export(dest/"final.pt",net)
        meta.update(**size(net),key=k,recipe=list(q.CONFIG[k]),frozen_fit=str(source/"final.pt"),
                    calibration_count=count,new_steps=0,calibration_seconds=elapsed,
                    original_fit_seconds=meta["fit_seconds"],fit_seconds=0.,peak_MiB=0,
                    file_bytes=(dest/"final.pt").stat().st_size)
        validate(side,k,meta)
        b.save(dest/"frozen.json",meta)
        print("FROZEN",side,k,meta["parameters"],flush=True)


def completed_lora(group):
    state = b.read(ORIGINAL/"state.json")
    if state["running"] or f"lora-fit-G{group}" not in state["done"]:
        raise ValueError("No completed LoRa fit at handoff")
    if any("-predict-" in t or "-score-" in t for t in state["done"]):
        raise ValueError("Original owner entered evaluation")
    for key in q.group_keys(group):
        source = ORIGINAL/"lora"/key
        meta = b.read(source/"frozen.json")
        validate("lora",key,meta)
        if (source/"final.pt").stat().st_size!=meta["file_bytes"]:
            raise ValueError("Incomplete LoRa fit")
        dest = ROOT/"lora"/key
        dest.mkdir()
        shutil.copyfile(source/"final.pt",dest/"final.pt")
        shutil.copyfile(source/"frozen.json",dest/"frozen.json")
        print("REUSED",key,meta["parameters"],flush=True)


def tasks():
    return routine.tasks(root=ROOT,recipe=q)


def required(stage,side):
    if stage=="prepare":
        return 4700 if side=="lora" else 3600
    if stage=="fit":
        return 3400 if side=="lora" else 2300
    return 5300 if side=="lora" else 3800


class Capacity:
    def __init__(self):
        self.since = {}

    def __call__(self,job,running):
        _,stage,(_,side,_),_,_ = job
        if side=="lora" and stage=="fit":
            return [None] if sum(g is None for _,g,_,_ in running.values())<3 else []
        choices = prior.bank.gpu_choices(job,running,budget=required)
        now = time.monotonic()
        key = (stage,side)
        last = self.since.get(key,{})
        self.since[key] = {g:last.get(g,now) for g in choices}
        return [g for g in choices if now-self.since[key][g]>=30]


if __name__=="__main__":
    if len(sys.argv)==1:
        dispatch(ROOT,tasks(),96,"btl1_adaptive_run.py","btl1_adaptive_run.py",set,Capacity())
    else:
        policy()
        mode,side,key = sys.argv[1:]
        if side not in b.SIDES:
            raise ValueError("Wrong dataset")
        if mode=="score":
            from score_lcd6_shared import run
            run(side,key,ROOT,q.KEYS,controls=("SFX5",))
        elif mode=="fit" and side=="lora":
            completed_lora(int(key[1:]))
        elif mode=="fit":
            freeze(side,int(key[1:]))
        else:
            if side=="wisig":
                import rx_run
                rx_run.bind()
            if mode=="prepare":
                prepare(side)
            elif mode=="predict":
                routine.predict(side,int(key[1:]),root=ROOT,recipe=q,loader=restore,shared=q.grouped)
            else:
                raise ValueError("Unknown operation")
