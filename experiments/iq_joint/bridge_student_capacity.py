"""Capacity-only handoff. Reuse the complete WiSig side without a second prediction."""
from pathlib import Path
import shutil
import sys
import time

import bindings as b
import bridge_student_run as student
from bridge_student_run import q,signature,validate
from lcd6_shared_dispatch import dispatch
from fit import load

ORIGINAL = student.ROOT
ROOT = b.RUNS/"20261222-phase1-btr1-student-wisig-lora-m48-r02"


def restore(side,k):
    folder = ROOT/side/k
    meta = b.read(folder/"frozen.json")
    validate(side,k,meta)
    net = load(folder/"final.pt",q.Student(k,b.N[side])).eval().requires_grad_(False)
    if any(meta[t]!=v for t,v in student.size(net).items()):
        raise ValueError("Incorrect student size")
    return net


def tasks():
    # Each LoRa row keeps the original operation, dependencies and outputs.
    rows = [(name,mode,args,deps,[ROOT/f.relative_to(ORIGINAL) for f in paths])
            for name,mode,args,deps,paths in student.tasks() if args[1]=="lora"]
    files = [ROOT/"wisig"/k/"paired.json" for k in q.KEYS]
    rows.insert(0,("wisig-reuse-all","fit",["reuse","wisig","all"],[],files+[ROOT/"wisig"/"contrasts.json"]))
    return rows


def copy_completed():
    status = b.read(ORIGINAL/"state.json")
    if (status["failed"] or status["running"] or len(status["done"])!=90
            or "wisig-score-pairs" not in status["done"]
            or any(not k.startswith("wisig-") for k in status["done"])
            or (sys.platform=="linux" and (Path("/proc")/str(status["pid"])/"cmdline").exists())):
        raise ValueError("Original owner is not retired at the dataset boundary")
    side = "wisig"
    for k in q.KEYS:
        source = ORIGINAL/side/k
        target = ROOT/side/k
        info = b.read(source/"frozen.json")
        validate(side,k,info)
        if (info["file_bytes"]!=(source/"final.pt").stat().st_size
                or b.read(source/"complete.json")["truth_read"]
                or b.read(source/"metrics.json")["arm"]!=k
                or f"wisig-score-{k}" not in status["done"]):
            raise ValueError("Incomplete WiSig transfer")
        target.mkdir()
        for name in ("final.pt","frozen.json","cost.json","held.json","complete.json",
                     "predictions.npz","metrics.json","results.csv","paired.json"):
            shutil.copyfile(source/name,target/name)
        print("COMPLETE_SIDE_REUSED",side,k,flush=True)
    for name in ("source.json","contrasts.json"):
        shutil.copyfile(ORIGINAL/side/name,ROOT/side/name)


def required(stage,side):
    if side!="lora":
        raise ValueError("No new WiSig operation")
    if stage=="prepare":
        return 8700
    if stage=="predict":
        return 5100
    peak = b.read(ROOT/side/"source.json")["reserved_MiB"]
    return max(7900,int(peak*1.1)+1500)


class Capacity:
    def __init__(self):
        self.since = {}

    def __call__(self,job,running):
        if job[2][0]=="reuse":
            return [None]
        choices = student.bank.gpu_choices(job,running,budget=required)
        now = time.monotonic()
        key = job[1]
        last = self.since.get(key,{})
        self.since[key] = {g:last.get(g,now) for g in choices}
        return [g for g in choices if now-self.since[key][g]>=30]


if __name__=="__main__":
    if len(sys.argv)==1:
        dispatch(ROOT,tasks(),48,"bridge_student_capacity.py","bridge_student_capacity.py",set,Capacity())
    else:
        student.ROOT = ROOT
        student.policy()
        mode,side,k = sys.argv[1:]
        if (mode,side,k)==("reuse","wisig","all"):
            copy_completed()
        elif side!="lora":
            raise ValueError("Unexpected side")
        elif mode=="prepare":
            student.prepare(side)
        elif mode=="fit" and k.startswith("source"):
            student.extract(side,int(k[6:]))
        elif mode=="fit":
            student.fit(side,k)
        elif mode=="predict":
            student.bank.predict(side,k,root=ROOT,loader=restore)
        elif mode=="score":
            from score_lcd6_shared import run
            run(side,k,ROOT,q.KEYS,controls=("SFX5",))
        else:
            raise ValueError("Unknown operation")
