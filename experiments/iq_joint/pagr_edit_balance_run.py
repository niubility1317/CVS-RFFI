"""Apply fixed edit gains to frozen direct fits and compare seven views to BAG42."""
import shutil
import sys
import time

import numpy as np
import torch

import bindings as b
import pagr_direct_run as parent
import pagr_edit_balance as q
from fit import load, policy
from lcd6_shared_dispatch import dispatch
from sfx5_mobile import size


ROOT = b.RUNS/"20261222-phase1-pagr-edit-balance-wisig-lora-m192-r01"


def inherited(side, source):
    if source not in q.SOURCES:
        raise ValueError("Ineligible direct fit")
    path = parent.ROOT/side/source
    info = b.read(path/"frozen.json")
    parent.validate(side,source,info)
    if (info["style"]!="matched" or info["recipe"][1:]!=[1.,1.4,.5]
            or info["file_bytes"]!=(path/"final.pt").stat().st_size):
        raise ValueError("Wrong direct calibration")
    return path,info


def validate(side,k,info):
    source = q.ALL_RECIPES[k][0]
    path,old = inherited(side,source)
    for field in ("side","parent_key","parent","center","steps","seed","recipe_origin",
                  "parameters","real_scalars","state_bytes","U_label_reads","target_reads",
                  "f_updated","style","frozen_fit","calibration_count","cumulative_steps"):
        expected = old["recipe"] if field=="recipe_origin" else old[field]
        if info[field]!=expected:
            raise ValueError("Inconsistent direct ancestry: "+field)
    if (info["key"]!=k or info["recipe"]!=list(q.ALL_RECIPES[k]) or info["new_steps"]!=0
            or info["source_export"]!=str(path/"final.pt") or info["file_bytes"]!=old["file_bytes"]):
        raise ValueError("Changed frozen fit or different split gain")


def restore(side,k,*,root=ROOT):
    d = root/side/k
    info = b.read(d/"frozen.json")
    validate(side,k,info)
    if info["file_bytes"]!=(d/"final.pt").stat().st_size:
        raise ValueError("Incomplete gain export")
    model = load(d/"final.pt",q.EditBalance(k,b.N[side])).eval().requires_grad_(False)
    if any(info[name]!=v for name,v in size(model).items()):
        raise ValueError("Incorrect deployable size")
    return model


@torch.no_grad()
def prepare(side,*,root=ROOT,recipe=q):
    src = b.source_parent(side)/"R0"/(b.VIEWS[1]+".npy")
    y = b.tensor(np.load(src,mmap_mode="r",allow_pickle=False)[:4,0])
    for idx,source in enumerate(recipe.SOURCES):
        inherited(side,source)
        net = parent.restore(side,source).cuda()
        baseline = net(y)
        width = len(recipe.PLANS)//8
        for group in (idx*width,(idx+1)*width-1):
            models = {k:q.EditBalance(k,b.N[side]).eval().cuda() for k in recipe.group_keys(group)}
            for k,m in models.items():
                m.load_state_dict(net.state_dict(),strict=True)
            outputs = q.grouped(models,y)
            first = next(iter(models.values()))
            parts = q.adaptive.packet(first,y)
            z = q.render(parts,first.adjust,(source,1.,1.4,1.4,.5))
            torch.testing.assert_close(z,baseline,rtol=1.e-5,atol=1.e-5)
            for k,m in models.items():
                torch.testing.assert_close(outputs[k],m(y),rtol=.0001,atol=.0001)
                torch.testing.assert_close(outputs[k][:1],m(y[:1]),rtol=.001,atol=.001)
        print("REAL_CHECKPOINT_NO_QUERY_PASS",side,source,flush=True)
    b.save(root/side/"source.json",dict(side=side,sources=list(recipe.SOURCES),new_steps=0,
           target_reads=0,U_label_reads=0,reserved_MiB=torch.cuda.max_memory_reserved()//2**20))


def freeze(side,group,*,root=ROOT,recipe=q):
    for key in recipe.group_keys(group):
        path,old = inherited(side,recipe.CONFIG[key][0])
        dest = root/side/key
        dest.mkdir()
        shutil.copyfile(path/"final.pt",dest/"final.pt")
        info = dict(old,key=key,recipe=list(recipe.CONFIG[key]),recipe_origin=old["recipe"],
                    source_export=str(path/"final.pt"),new_steps=0)
        validate(side,key,info)
        if (dest/"final.pt").stat().st_size!=info["file_bytes"]:
            raise ValueError("Incomplete copy")
        b.save(dest/"frozen.json",info)
        print("FROZEN",side,key,flush=True)


def tasks(*,root=ROOT,recipe=q):
    rows = []
    def add(side,stage,suffix,deps,files):
        rows.append((side+"-"+stage+"-"+suffix,stage,[stage,side,suffix],
                     [side+"-"+d for d in deps],[root/side/f for f in files]))
    for side in ("lora","wisig"):
        add(side,"prepare","source",[],["source.json"])
    for group in range(len(recipe.KEYS)//8):
        g = "G"+str(group)
        keys = recipe.group_keys(group)
        for side in ("lora","wisig"):
            add(side,"fit",g,["prepare-source"],[k+"/frozen.json" for k in keys])
            add(side,"predict",g,["fit-"+g],[k+"/complete.json" for k in keys])
            for k in keys:
                add(side,"score",k,["predict-"+g],[k+"/paired.json"])
    return rows


def required(stage,side):
    if stage=="prepare":
        return 3700 if side=="lora" else 2300
    return 5200 if side=="lora" else 3200


class Capacity:
    def __init__(self):
        self.since = {}

    def __call__(self,job,running):
        _,stage,(_,side,_),_,_ = job
        if stage=="fit":
            return [None] if sum(g is None for _,g,_,_ in running.values())<3 else []
        choices = parent.bank.gpu_choices(job,running,budget=required,priority=parent)
        now = time.monotonic()
        key = (stage,side)
        last = self.since.get(key,{})
        self.since[key] = {g:last.get(g,now) for g in choices}
        return [g for g in choices if now-self.since[key][g]>=30]


if __name__=="__main__":
    if len(sys.argv)==1:
        dispatch(ROOT,tasks(),2*len(q.KEYS),"pagr_edit_balance_run.py","pagr_edit_balance_run.py",set,Capacity())
    else:
        policy()
        mode,side,key = sys.argv[1:]
        if side not in b.SIDES:
            raise ValueError("Wrong side")
        if mode=="score":
            parent.score_one(side,key,root=ROOT,keys=q.KEYS)
        elif mode=="fit":
            freeze(side,int(key[1:]))
        else:
            if side=="wisig":
                import rx_run
                rx_run.bind()
            if mode=="prepare":
                prepare(side)
            elif mode=="predict":
                parent.predict(side,int(key[1:]),root=ROOT,recipe=q,loader=restore)
            else:
                raise ValueError("Invalid stage")
