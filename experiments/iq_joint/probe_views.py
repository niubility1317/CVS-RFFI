"""Scene-parallel development inference. No score-side access until all seven are merged."""
import time
import numpy as np
import torch
import bindings as b
from frozen_guide_run import FrozenStudy
from lcf_prune_run import benchmark
from pagr_direct_run import bag_reference
from panel import PANEL
from predict import decide
from sfx5_mobile import rms


@torch.no_grad()
def predict(root,side,index,recipe,loader,keys=None):
    scene = b.VIEWS[index]
    models = {k:loader(side,k).cuda() for k in (recipe.KEYS if keys is None else keys)}
    ref,exact,_ = b.get_reader(side)
    guard = FrozenStudy("FG04")
    guard.begin_reader(ref)
    if index==0:
        cache = np.load(b.source_parent(side)/"R0"/(b.VIEWS[1]+".npy"),mmap_mode="r",allow_pickle=False)
        source = b.tensor(cache[:36,0])
        reference = bag_reference(side).cuda()
        measured = benchmark({"BAG42":reference,**models},source,exact,ref,side)
        replay = recipe.grouped(models,source[:8])
        for k,m in models.items():
            torch.testing.assert_close(m(source[:8]),replay[k],atol=.0001,rtol=.0001)
            sub = {name:measured[name] for name in ("BAG42",k)}
            b.save(root/side/k/"cost.json",dict(gpu=torch.cuda.get_device_name(),measurements=sub,
                   warmup=4,n=32,peak_MiB=torch.cuda.max_memory_allocated()//2**20))
        del reference
    started = time.monotonic()
    batch = 24 if side=="lora" else 256
    data = {k:{} for k in models}
    for name,view,x,ids in b.observed(side,panel=True,only_view=scene):
        if view!=scene or ids is None or name+"__ids" in next(iter(data.values())):
            raise ValueError("Wrong scene or physical subset")
        records = {k:[] for k in models}
        for i in range(0,len(x),batch):
            y = b.tensor(x[i:i+batch])
            raw = decide(ref,exact(y),side)
            for k,z in recipe.grouped(models,y).items():
                if not z.isfinite().all() or y.shape!=z.shape:
                    raise ValueError("Invalid single packet output")
                restored = decide(ref,exact(z),side)
                delta = (z-y).abs().square().mean(1).sqrt()/rms(y).flatten()
                records[k].append(torch.stack((raw,restored,delta),1).cpu())
        for k in models:
            data[k][name+"__"+view] = np.asarray(torch.cat(records[k]).tolist(),dtype=np.float32)
            data[k][name+"__ids"] = ids
        print("PREDICT",side,name,view,len(x),round(time.monotonic()-started,2),flush=True)
    guard.end_reader(ref)
    for k in models:
        with (root/side/k/f"part{index}.npz").open("xb") as f:
            np.savez_compressed(f,**data[k],seconds=time.monotonic()-started)
    print("PART_FROZEN",side,index,flush=True)


def merge_one(folder,side,key,group=0):
    values = {}
    seconds = []
    cohorts = None
    for i,v in enumerate(b.VIEWS):
        with np.load(folder/f"part{i}.npz",allow_pickle=False) as part:
            names = {x[:-5] for x in part.files if x.endswith("__ids")}
            if len(names)!=(15 if side=="lora" else 2) or (cohorts is not None and names!=cohorts):
                raise ValueError("Incorrect receiver or split groups")
            cohorts = names
            seconds.append(float(part["seconds"]))
            for name in sorted(names):
                ids = part[name+"__ids"]
                n = 400 if side=="lora" else b.SPLITS[name]//5
                if len(ids)!=n or (i and not np.array_equal(values[name+"__ids"],ids)):
                    raise ValueError("Different packet ordering across scenes")
                values[name+"__ids"] = ids
                field = name+"__"+v
                pred = part[field]
                if pred.shape!=(n,3) or not np.isfinite(pred).all():
                    raise ValueError("Wrong paired decisions")
                values[field] = pred
    with (folder/"predictions.npz").open("xb") as stream:
        np.savez_compressed(stream,**values)
    b.save(folder/"complete.json",dict(side=side,arm=key,views=list(b.VIEWS),modes=["raw","restored"],
           panel=PANEL,truth_read=False,group=group,seconds=sum(seconds),worker_seconds=seconds))
    print("PREDICTIONS_FROZEN",side,key,flush=True)


def tasks(root,keys):
    jobs = []
    for side in ("lora","wisig"):
        def add(stage,key,deps,files):
            jobs.append((side+"-"+stage+"-"+key,stage,[stage,side,key],[side+"-"+s for s in deps],
                         [root/side/f for f in files]))
        add("prepare","source",[],["source.json"])
        add("fit","G0",["prepare-source"],[k+"/frozen.json" for k in keys])
        for i in range(len(b.VIEWS)):
            files = [k+f"/part{i}.npz" for k in keys]
            if not i:
                files.extend([k+"/cost.json" for k in keys])
            add("predict",f"part{i}",["fit-G0"],files)
        add("score","join",[f"predict-part{i}" for i in range(len(b.VIEWS))],[k+"/complete.json" for k in keys])
        for k in keys:
            add("score",k,["score-join"],[k+"/paired.json"])
    return jobs
