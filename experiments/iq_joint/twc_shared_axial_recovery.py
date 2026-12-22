"""Continue the RAX matrix after a pre-update allocation failure in r01."""
import shutil
import sys
import time

import bindings as b
import twc_shared_axial_run as first
from fit import load,policy
from lcd6_shared_dispatch import dispatch
from twc_shared_axial_run import q,prev,signature,validate

ROOT = b.RUNS/"20261222-phase1-twc3-shared-axial-wisig-lora-m24-r02"
# Only the 12 active fits at r01's stop. All predictions and scoring belong to r02.
INHERIT = {"lora": ("RAX0","RAX1","RAX2","RAX3","RAX4","RAX5"),
           "wisig": ("RAX0","RAX1","RAX2","RAX4","RAX5","RAX10")}


def restore(side,k):
    folder = ROOT/side/k
    validate(side,k,b.read(folder/"frozen.json"))
    return load(folder/"final.pt",q.SharedAxial(k,b.N[side])).eval().requires_grad_(False)


def tasks():
    jobs = first.timing.tasks(root=ROOT,keys=q.KEYS)
    for _,stage,args,_,_ in jobs:
        _,side,k = args
        if stage=="fit" and k in INHERIT[side]:
            args[0] = "reuse"
    return jobs


def reuse(side,k):
    source = first.ROOT/side/k
    state = b.read(first.ROOT/"state.json")
    if k not in INHERIT[side] or f"{side}-fit-{k}" not in state["done"]:
        raise ValueError("Original job is not complete")
    meta = b.read(source/"frozen.json")
    validate(side,k,meta)
    if meta["file_bytes"]!=(source/"final.pt").stat().st_size:
        raise ValueError("Incomplete original export")
    target = ROOT/side/k
    target.mkdir()
    shutil.copyfile(source/"final.pt",target/"final.pt")
    shutil.copyfile(source/"frozen.json",target/"frozen.json")
    print("REUSED",source,meta["steps"],flush=True)


def required(stage,side):
    if stage=="prepare":
        return 8700 if side=="lora" else 4200
    if stage=="predict":
        return 6400 if side=="lora" else 4400
    peak = b.read(ROOT/side/"source.json")["reserved_MiB"]
    return max(8300 if side=="lora" else 4200,int(peak*1.12)+1700)


class StableCards:
    def __init__(self):
        self.since = {}

    def __call__(self,job,running):
        name,stage,(mode,side,k),_,_ = job
        if mode=="reuse":
            state = b.read(first.ROOT/"state.json")
            if name in state["running"]:
                return []
            # Run a CPU copy only after completion. A missing or failed source
            # is reported by reuse() and triggers the normal technical stop.
            return [None]
        choices = prev.gpu_choices(job,running,budget=required)
        now = time.monotonic()
        key = (stage,side)
        last = self.since.get(key,{})
        self.since[key] = {g:last.get(g,now) for g in choices}
        return [g for g in choices if now-self.since[key][g]>=30]


if __name__=="__main__":
    if len(sys.argv)==1:
        dispatch(ROOT,tasks(),24,"twc_shared_axial_recovery.py","twc_shared_axial_recovery.py",
                 set,StableCards())
    else:
        policy()
        mode,side,key = sys.argv[1:]
        if side not in b.SIDES:
            raise ValueError("Wrong dataset")
        if mode=="score":
            from score_lcd6_shared import run
            run(side,key,ROOT,q.KEYS,controls=("SFX5",))
        elif mode=="reuse":
            reuse(side,key)
        else:
            if side=="wisig":
                import rx_run
                rx_run.bind()
            if mode=="prepare":
                first.timing.prepare(side,root=ROOT,recipe=q,factory=q.SharedAxial,
                                     metadata=signature,check=validate)
            elif mode=="fit":
                if key in INHERIT[side] or (first.ROOT/side/key/"frozen.json").exists():
                    raise ValueError("Would duplicate a fit")
                prev.fit(side,key,root=ROOT,factory=q.SharedAxial,recipe=q,with_modes=True,
                         accumulate=q.accumulate,signature=signature,validate=validate)
            elif mode=="predict":
                prev.predict(side,key,root=ROOT,loader=restore)
            else:
                raise ValueError("Unknown operation")
