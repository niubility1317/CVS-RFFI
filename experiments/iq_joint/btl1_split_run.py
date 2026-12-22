"""Evaluate fixed decompositions of eight original BTL1 source fits per side."""
import shutil
import sys

import numpy as np
import torch

import bindings as b
import btl1_residual_run as prior
import btl1_split as q
import rca5_gain_bridge_run as routine
from fit import load,policy
from frozen_guide_run import FrozenStudy
from lcd6_shared_dispatch import dispatch
from predict import decide
from sfx5_mobile import size

ROOT = b.RUNS/"20261222-phase1-btl1-split-wisig-lora-m48-r01"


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
                 "U_label_reads","target_reads","f_updated","parameters","real_scalars","file_bytes"):
        if obj[name]!=old[name]:
            raise ValueError("Incorrect source fit")
    if (obj["key"]!=k or obj["recipe"]!=list(q.CONFIG[k]) or obj["new_steps"]!=0
            or obj["frozen_fit"]!=str(source/"final.pt")):
        raise ValueError("Wrong gain or center path")


def restore(side,k):
    path = ROOT/side/k
    meta = b.read(path/"frozen.json")
    validate(side,k,meta)
    if meta["file_bytes"]!=(path/"final.pt").stat().st_size:
        raise ValueError("Incomplete copy")
    model = load(path/"final.pt",q.SplitStudent(k,b.N[side])).eval().requires_grad_(False)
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
        models = {k:q.SplitStudent(k,b.N[side]).cuda().eval() for k in keys}
        for m in models.values():
            m.load_state_dict(teacher.state_dict(),strict=True)
        results = q.grouped(models,y)
        one = models[keys[0]]
        pieces = one.run(y,*one.core.observe(y))
        torch.testing.assert_close(q.apply(pieces,(center,1.,1.)),teacher(y),atol=.0001,rtol=.0001)
        for k,m in models.items():
            torch.testing.assert_close(m(y),results[k],atol=.0001,rtol=.0001)
            torch.testing.assert_close(m(y[:1]),results[k][:1],atol=.001,rtol=.001)
            decide(reader,exact(results[k]),side)
    guard.end_reader(reader)
    print("REAL_CHECKPOINT_NO_QUERY_PASS",side,flush=True)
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
        validate(side,k,meta)
        if (dest/"final.pt").stat().st_size!=meta["file_bytes"]:
            raise ValueError("Incomplete copy")
        b.save(dest/"frozen.json",meta)
        print("FROZEN",side,k,meta["parameters"],flush=True)


def tasks():
    return routine.tasks(root=ROOT,recipe=q)


if __name__=="__main__":
    if len(sys.argv)==1:
        dispatch(ROOT,tasks(),96,"btl1_split_run.py","btl1_split_run.py",set,routine.Capacity())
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
