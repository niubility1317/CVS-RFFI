"""Reuse all four frozen risk fits per side for a paired gain comparison."""
import shutil
import sys
import time

import numpy as np
import torch

import bindings as b
import rca5_decision_bridge_run as prior
import rca5_gain_bridge as q
from fit import load,policy
from frozen_guide_run import FrozenStudy
from lcd6_shared_dispatch import dispatch
from lcf_prune_run import benchmark
from panel import PANEL
from predict import decide
from sample_field import rms
from sfx5_mobile import size


ROOT = b.RUNS/"20261222-phase1-rca5-gain-bridge-wisig-lora-m48-r01"
bank = prior.base.bank


def inherited(side,k):
    if side not in b.SIDES or k not in q.KEYS:
        raise ValueError("Wrong side or configuration")
    key = q.CONFIG[k][0]
    original = prior.ROOT/side/key
    meta = b.read(original/"frozen.json")
    prior.validate(side,key,meta)
    if meta["file_bytes"]!=(original/"final.pt").stat().st_size:
        raise ValueError("Incomplete BPD fit")
    return original,meta


def validate(side,k,obj):
    source,original = inherited(side,k)
    for name in ("side","parent","parent_key","seed","steps","family","U_label_reads",
                 "target_reads","f_updated","parameters","real_scalars","file_bytes"):
        if obj[name]!=original[name]:
            raise ValueError("Incorrect fit or teacher")
    if (obj["key"]!=k or obj["recipe"]!=list(q.CONFIG[k])
            or obj["frozen_fit"]!=str(source/"final.pt") or obj["new_steps"]!=0):
        raise ValueError("Incorrect amplitude or inherited fit")


def restore(side,k):
    dest = ROOT/side/k
    meta = b.read(dest/"frozen.json")
    validate(side,k,meta)
    net = load(dest/"final.pt",q.GainBridge(k,b.N[side])).eval().requires_grad_(False)
    if any(meta[t]!=v for t,v in size(net).items()):
        raise ValueError("Incorrect exported size")
    return net


@torch.no_grad()
def prepare(side):
    # A same-side source check only. No target arrays are visited before prediction.
    rows = []
    reader,exact,_ = b.get_reader(side)
    guard = FrozenStudy("FG04")
    guard.begin_reader(reader)
    source = np.load(b.source_parent(side)/"R0"/(b.VIEWS[1]+".npy"),mmap_mode="r",allow_pickle=False)
    y = b.tensor(source[:4,0])
    for group in (0,7):
        keys = q.group_keys(group)
        folder,meta = inherited(side,keys[0])
        net = load(folder/"final.pt",q.GainBridge(keys[0],b.N[side])).cuda().eval()
        result = net.grouped(y,keys)
        for k in keys:
            direct = load(folder/"final.pt",q.GainBridge(k,b.N[side])).cuda().eval()
            torch.testing.assert_close(direct(y),result[k],atol=.0001,rtol=.0001)
            torch.testing.assert_close(direct(y[:1]),result[k][:1],atol=.001,rtol=.001)
            decide(reader,exact(result[k]),side)
            rows.append(k)
    guard.end_reader(reader)
    print("REAL_CHECKPOINT_NO_QUERY_PASS",side,rows,flush=True)
    b.save(ROOT/side/"source.json",dict(side=side,source_fits=[str(inherited(side,k)[0])
           for k in q.KEYS[::6]],target_reads=0,U_label_reads=0,new_steps=0))


def freeze(side,group):
    for k in q.group_keys(group):
        source,meta = inherited(side,k)
        dest = ROOT/side/k
        dest.mkdir()
        shutil.copyfile(source/"final.pt",dest/"final.pt")
        meta.update(key=k,recipe=list(q.CONFIG[k]),frozen_fit=str(source/"final.pt"),new_steps=0,
                    original_fit_seconds=meta["fit_seconds"],fit_seconds=0.,peak_MiB=0)
        if (dest/"final.pt").stat().st_size!=meta["file_bytes"]:
            raise ValueError("Incomplete copy")
        validate(side,k,meta)
        b.save(dest/"frozen.json",meta)
        print("FROZEN",side,k,meta["frozen_fit"],flush=True)


@torch.no_grad()
def predict(side,group,*,root=ROOT,recipe=q,loader=restore,shared=None):
    keys = recipe.group_keys(group)
    students = {k:loader(side,k).cuda() for k in keys}
    student = students[keys[0]]
    def evaluate(y):
        return student.grouped(y,keys) if shared is None else shared(students,y)
    reference = bank.prev.last.restore(side,"DCR4","DGD0").cuda()
    parent = bank.prev.stage.parent(side).cuda()
    ref,exact,_ = b.get_reader(side)
    guard = FrozenStudy("FG04")
    guard.begin_reader(ref)
    view = np.load(b.source_parent(side)/"R0"/(b.VIEWS[1]+".npy"),mmap_mode="r",allow_pickle=False)
    source = b.tensor(view[:36,0])
    models = {"DCR4":reference,"SFX5":parent,**students}
    measured = benchmark(models,source,exact,ref,side)
    replay = evaluate(source[:8])
    for k in keys:
        torch.testing.assert_close(students[k](source[:8]),replay[k],atol=.0001,rtol=.0001)
        sub = {tag:measured[tag] for tag in ("DCR4","SFX5",k)}
        b.save(root/side/k/"cost.json",dict(gpu=torch.cuda.get_device_name(),measurements=sub,
               warmup=4,n=32,peak_MiB=torch.cuda.max_memory_allocated()//2**20))
        b.save(root/side/k/"held.json",bank.bank.r.held(side,reference,students[k],ref,exact))
    del reference,parent,models
    guard.end_reader(ref)
    data = {k:{} for k in keys}
    start = time.monotonic()
    batch = 32 if side=="lora" else 256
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


def tasks(*,root=ROOT,recipe=q):
    rows = []
    for side in ("lora","wisig"):
        def add(mode,k,deps,files):
            rows.append((side+"-"+mode+"-"+k,mode,[mode,side,k],
                         [side+"-"+d for d in deps],[root/side/f for f in files]))
        add("prepare","source",[],["source.json"])
        for group in range(8):
            suffix = "G"+str(group)
            keys = recipe.group_keys(group)
            add("fit",suffix,["prepare-source"],[k+"/frozen.json" for k in keys])
            add("predict",suffix,["fit-"+suffix],[k+"/complete.json" for k in keys])
            for k in keys:
                add("score",k,["predict-"+suffix],[k+"/paired.json"])
        add("score","pairs",["score-"+k for k in recipe.KEYS],["contrasts.json"])
    return rows


def required(stage,side):
    if stage=="prepare":
        return 4700 if side=="lora" else 3600
    return 5300 if side=="lora" else 3800


class Capacity:
    def __init__(self):
        self.since = {}

    def __call__(self,job,running):
        _,stage,(_,side,_),_,_ = job
        if stage=="fit":
            return [None] if sum(g is None for _,g,_,_ in running.values())<3 else []
        choices = bank.gpu_choices(job,running,budget=required,priority=prior,
                                   other_queues=(prior.base.concurrent,),defer_pending=False)
        now = time.monotonic()
        key = (stage,side)
        last = self.since.get(key,{})
        self.since[key] = {g:last.get(g,now) for g in choices}
        return [g for g in choices if now-self.since[key][g]>=30]


if __name__=="__main__":
    if len(sys.argv)==1:
        dispatch(ROOT,tasks(),48,"rca5_gain_bridge_run.py","rca5_gain_bridge_run.py",set,Capacity())
    else:
        policy()
        mode,side,key = sys.argv[1:]
        if side not in b.SIDES:
            raise ValueError("Wrong dataset")
        if mode=="score":
            from score_lcd6_shared import run
            run(side,key,ROOT,q.KEYS,controls=("SFX5",))
        elif mode=="fit":
            freeze(side,int(key[1:]))
        else:
            if side=="wisig":
                import rx_run
                rx_run.bind()
            if mode=="prepare":
                prepare(side)
            elif mode=="predict":
                predict(side,int(key[1:]))
            else:
                raise ValueError("Unknown operation")
