"""Second batch. One frozen same-key DCP parent for WiSig and LoRa."""
import sys
import time
import copy
import subprocess

import torch

import bindings as b
import sfx5_directions as d
import sfx5_guard_run as stage
import sfx5_mobile_run as bank
import lcd6_shared_run as r
from fit import policy, load, export
from lcf_prune_run import stats
from lcd6_shared_dispatch import dispatch

ROOT = b.RUNS/"20261221-phase1-sfx5-direction-guard-wisig-lora-m24-r01"
SEED = 2026122192


def link(side,parent):
    if parent not in stage.d.KEYS or side not in b.SIDES:
        raise ValueError("Invalid parent identity")
    return stage.ROOT/side/parent


def signature(side,k,parent):
    native,analysis,seq = d.CONFIG[k]
    return dict(side=side,key=k,parent=str(link(side,parent)/"final.pt"),parent_key=parent,
                widths=[native,analysis],sequential=seq,seed=SEED,steps=0,
                calibration=832 if k!=d.KEYS[0] else 0,
                target_reads=0,U_label_reads=0,f_updated=False)


def expected(k,parent):
    w,u,_ = d.CONFIG[k]
    return stage.COUNTS[stage.d.KEYS.index(parent)]-1357-4*577*(2*(96-w)+6*(96-u))


def validate(side,k,parent,obj):
    if (any(obj.get(t)!=v for t,v in signature(side,k,parent).items())
            or obj["parameters"]!=expected(k,parent)):
        raise ValueError("Invalid source or projection sizes")


def restore(side,k,parent):
    path = ROOT/side/k
    validate(side,k,parent,b.read(path/"frozen.json"))
    return load(path/"final.pt",d.build(parent,k,b.N[side])).eval().requires_grad_(False)


def calibration_rows(gen):
    groups = bank.batches(gen)
    return torch.cat([next(groups)[0] for _ in range(2)])


@torch.no_grad()
def prepare(side,parent):
    teacher = stage.restore(side,parent).cuda()
    model = d.inactive(copy.deepcopy(teacher).cpu()).eval().requires_grad_(False).cuda()
    ids = r.bank.ids_for(side)
    gen = torch.Generator().manual_seed(SEED)
    signals,indices = [],[]
    for j in range(8):
        q = bank.bank(side,j,ids)
        indices.append(q["ids"])
        signals.append(q["data"]["y"][calibration_rows(gen)])
    y = torch.cat(signals)
    source = torch.cat(indices)
    if source.unique().numel()!=2400 or len(y)!=832 or source.min()<b.ROLES[side][0]:
        raise ValueError("Source U coverage")
    sample = y[:8].cuda()
    torch.testing.assert_close(teacher(sample),model(sample),atol=.001,rtol=.001)
    z = torch.cat([d.prefix(model,x.cuda()).cpu() for x in y.split(32)])
    small = copy.deepcopy(model)
    d.distill(small,d.KEYS[6],y[:52].cuda(),z[:52].cuda())
    trial = small(sample)
    torch.testing.assert_close(trial,d.finish(small,d.prefix(model,sample),sample),atol=.0001,rtol=.0001)
    torch.testing.assert_close(trial[:1],small(sample[:1]),atol=.001,rtol=.001)
    if not torch.isfinite(trial).all() or not z.isfinite().all():
        raise ValueError("Nonfinite teacher or pruned replay")
    print("REAL_CHECKPOINT_NO_QUERY_PASS",side,parent,len(y),flush=True)
    with (ROOT/side/"source.pt").open("xb") as f:
        torch.save(dict(side=side,parent=parent,ids=source,y=y,z=z),f)
    b.save(ROOT/side/"source.json",dict(parent=parent,side=side,observations=len(y),seed=SEED,
                                         target_reads=0,U_label_reads=0))


@torch.no_grad()
def fit(side,group,parent):
    teacher = stage.restore(side,parent)
    q = torch.load(ROOT/side/"source.pt",map_location="cpu",weights_only=True)
    ids = r.bank.ids_for(side)
    if (q["side"]!=side or q["parent"]!=parent or len(q["y"])!=832
            or not torch.equal(q["ids"],torch.cat([bank.physical_ids(j,ids) for j in range(8)]))):
        raise ValueError("Different source assignment or previous version")
    y,z = q["y"].cuda(),q["z"].cuda()
    for k in d.GROUPS[group]:
        start = time.monotonic()
        net = d.inactive(copy.deepcopy(teacher)).eval().requires_grad_(False).cuda()
        losses = d.distill(net,k,y,z)
        path = ROOT/side/k
        path.mkdir()
        net.cpu()
        export(path/"final.pt",net)
        meta = dict(**signature(side,k,parent),**stats(net),history=losses,
                    names=["block1","block2","block3","block4"],trainable=0,
                    file_bytes=(path/"final.pt").stat().st_size,fit_seconds=time.monotonic()-start,
                    peak_MiB=torch.cuda.max_memory_allocated()//2**20)
        validate(side,k,parent,meta)
        b.save(path/"frozen.json",meta)
        print("FROZEN",side,k,meta["parameters"],round(meta["fit_seconds"],2),flush=True)


def tasks(parent):
    rows = []
    for side in ("lora","wisig"):
        def add(name,key,deps,files):
            rows.append((side+"-"+name+"-"+key,name,[parent,name,side,key],
                        [side+"-"+x for x in deps],[ROOT/side/f for f in files]))
        add("prepare","source",[],["source.json"])
        for g,keys in enumerate(d.GROUPS):
            add("fit",str(g),["prepare-source"],[k+"/frozen.json" for k in keys])
            add("predict",str(g),["fit-"+str(g)],[k+"/complete.json" for k in keys])
            for k in keys:
                add("score",k,["predict-"+str(g)],[k+"/paired.json"])
        add("score","pairs",["score-"+k for k in d.KEYS],["contrasts.json"])
    return rows


def memory(job,running):
    key,mode,args,deps,files = job
    return stage.gpu_choices((key,mode,args[1:],deps,files),running)


if __name__=="__main__":
    parent = sys.argv[1]
    if parent not in stage.d.KEYS:
        raise ValueError("Not an eligible first-batch architecture")
    if len(sys.argv)==2:
        dispatch(ROOT,tasks(parent),24,"sfx5_directions_run.py","sfx5_directions_run.py",set,memory)
    else:
        policy()
        mode,side,key = sys.argv[2:]
        if side not in b.SIDES:
            raise ValueError("Invalid side")
        if mode=="score":
            from score_lcd6_shared import run
            run(side,key,ROOT,d.KEYS,controls=("SFX5",))
        else:
            if side=="wisig":
                import rx_run
                rx_run.bind()
            if mode=="prepare":
                prepare(side,parent)
            elif mode=="fit":
                fit(side,int(key),parent)
            elif mode=="predict":
                group = int(key)
                models = {k:restore(side,k,parent).cuda() for k in d.GROUPS[group]}
                stage.predict_group(side,group,models,ROOT,d.prefix,d.finish)
            else:
                raise ValueError("Unknown operation")
