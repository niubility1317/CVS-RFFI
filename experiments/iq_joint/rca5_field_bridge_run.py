"""First-stage structural variants on the four original RCA5 fits."""
import sys
import time

import torch

import bindings as b
import rca5_field_bridge as q
import rca5_gain_bridge_run as routine
from fit import export,load,policy
from lcd6_shared_dispatch import dispatch
from sfx5_mobile import size

ROOT = b.RUNS/"20261222-phase1-rca5-field-bridge-wisig-lora-m48-r01"


def inherited(side,k):
    if side not in b.SIDES or k not in q.KEYS:
        raise ValueError("Wrong side or field configuration")
    key = q.CONFIG[k][0]
    path = routine.prior.ROOT/side/key
    meta = b.read(path/"frozen.json")
    routine.prior.validate(side,key,meta)
    if meta["file_bytes"]!=(path/"final.pt").stat().st_size:
        raise ValueError("Incomplete frozen risk fit")
    return path,meta


def validate(side,k,obj):
    source,original = inherited(side,k)
    for name in ("side","parent","parent_key","seed","steps","family","U_label_reads","target_reads","f_updated"):
        if obj[name]!=original[name]:
            raise ValueError("Inconsistent frozen fit")
    removed = (96-q.CONFIG[k][-1])*(2048+1+160+512+1+160)
    if (obj["key"]!=k or obj["recipe"]!=list(q.CONFIG[k]) or obj["new_steps"]!=0
            or obj["frozen_fit"]!=str(source/"final.pt")
            or obj["parameters"]!=original["parameters"]-removed
            or obj["real_scalars"]!=original["real_scalars"]-removed):
        raise ValueError("Wrong field width or parameter count")


def restore(side,k):
    folder = ROOT/side/k
    info = b.read(folder/"frozen.json")
    validate(side,k,info)
    if info["file_bytes"]!=(folder/"final.pt").stat().st_size:
        raise ValueError("Incomplete field export")
    return load(folder/"final.pt",q.FieldBridge(k,b.N[side])).eval().requires_grad_(False)


def from_fit(side,k):
    directory,_ = inherited(side,k)
    weights = torch.load(str(directory/"final.pt"),map_location="cpu",weights_only=True,mmap=True)
    return q.FieldBridge(k,b.N[side],weights)


@torch.no_grad()
def prepare(side):
    import numpy as np
    source = np.load(b.source_parent(side)/"R0"/(b.VIEWS[1]+".npy"),mmap_mode="r",allow_pickle=False)
    y = b.tensor(source[:4,0])
    rows = []
    for group in (0,7):
        models = {k:from_fit(side,k).cuda() for k in q.group_keys(group)}
        out = q.grouped(models,y)
        for k,model in models.items():
            torch.testing.assert_close(out[k],model(y),atol=.0001,rtol=.0001)
            torch.testing.assert_close(out[k][:1],model(y[:1]),atol=.001,rtol=.001)
            rows.append(k)
    print("REAL_CHECKPOINT_NO_QUERY_PASS",side,rows,flush=True)
    b.save(ROOT/side/"source.json",dict(side=side,source_fits=[str(inherited(side,k)[0])
           for k in q.KEYS[::6]],target_reads=0,U_label_reads=0,new_steps=0))


def freeze(side,group):
    for k in q.group_keys(group):
        path,meta = inherited(side,k)
        net = from_fit(side,k)
        dest = ROOT/side/k
        dest.mkdir()
        export(dest/"final.pt",net)
        meta.update(**size(net),key=k,recipe=list(q.CONFIG[k]),frozen_fit=str(path/"final.pt"),
                    file_bytes=(dest/"final.pt").stat().st_size,new_steps=0,
                    original_fit_seconds=meta["fit_seconds"],fit_seconds=0.,peak_MiB=0)
        validate(side,k,meta)
        b.save(dest/"frozen.json",meta)
        print("FROZEN",side,k,meta["parameters"],flush=True)


def tasks():
    return routine.tasks(root=ROOT,recipe=q)


class Capacity:
    def __init__(self):
        self.since = {}

    def __call__(self,job,running):
        _,stage,(_,side,_),_,_ = job
        if stage=="fit":
            return [None] if sum(g is None for _,g,_,_ in running.values())<3 else []
        choices = routine.bank.gpu_choices(job,running,budget=routine.required,priority=routine,
                                          other_queues=(routine.prior.base.concurrent,),defer_pending=False)
        now = time.monotonic()
        key = (stage,side)
        last = self.since.get(key,{})
        self.since[key] = {g:last.get(g,now) for g in choices}
        return [g for g in choices if now-self.since[key][g]>=30]


if __name__=="__main__":
    if len(sys.argv)==1:
        dispatch(ROOT,tasks(),48,"rca5_field_bridge_run.py","rca5_field_bridge_run.py",set,Capacity())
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
                routine.predict(side,int(key[1:]),root=ROOT,recipe=q,loader=restore,shared=q.grouped)
            else:
                raise ValueError("Unknown operation")
