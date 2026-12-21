"""Distill folded response features and test pruning of complete decision paths."""
import copy
import sys
import time
import torch

import bindings as b
import dcr4_rank as d
import dcr4_blocks_run as prev
from dcr4_blocks_run import physical
import sfx5_guard_run as stage
from fit import policy, export, load
from lcd6_shared_dispatch import dispatch
from lcf_prune_run import stats


ROOT = b.RUNS/"20261221-phase1-dcr4-rank-wisig-lora-m32-r01"
SEED = 2026122194


def origin(side,parent):
    if side not in b.SIDES or parent not in ("ECA3",*prev.d.KEYS):
        raise ValueError("Invalid side or ancestor")
    return prev.origin(side,"TCA6","ECA3") if parent=="ECA3" else prev.ROOT/side/parent


def teacher_for(side,parent):
    origin(side,parent)
    return (prev.teacher_for(side,"TCA6","ECA3") if parent=="ECA3" else
            prev.restore(side,parent,"TCA6","ECA3"))


def signature(side,k,parent):
    return dict(side=side,key=k,parent=str(origin(side,parent)/"final.pt"),parent_key=parent,
                plan=list(d.PLANS[k]),seed=SEED,steps=0,calibration=832,
                target_reads=0,U_label_reads=0,f_updated=False)


def validate(side,k,parent,obj):
    if any(obj.get(t)!=v for t,v in signature(side,k,parent).items()):
        raise ValueError("Different ancestor or projection")


def restore(side,k,parent):
    folder = ROOT/side/k
    obj = b.read(folder/"frozen.json")
    validate(side,k,parent,obj)
    net = load(folder/"final.pt",d.build(k,parent,b.N[side])).eval().requires_grad_(False)
    if stats(net)["parameters"]!=obj["parameters"]:
        raise ValueError("Wrong student size")
    return net


@torch.no_grad()
def prepare(side,parent):
    model = teacher_for(side,parent).cuda()
    folder = prev.prev.ROOTS["tc"]/side
    info = b.read(folder/"source.json")
    q = torch.load(str(folder/"source.pt"),map_location="cpu",weights_only=True,mmap=True)
    if (q["side"]!=side or info["side"]!=side or info["parent"]!="DCR4"
            or info["target_reads"] or info["U_label_reads"] or info["seed"]!=SEED
            or not torch.equal(q["ids"],physical(side)) or len(q["y"])!=832
            or q["parent"]!="DCR4" or q["ids"].unique().numel()!=2400):
        raise ValueError("Wrong source cache")
    gen = torch.Generator().manual_seed(SEED)
    rx = torch.cat([stage.source_rx()[prev.prev.calibration_rows(gen)] for _ in range(8)])
    y = q["y"].cuda()
    base,features = [],[]
    for x in y.split(16):
        z = d.directions.prefix(model,x)
        base.append(z.cpu())
        features.append(model.base.common(x)[-1])
    z = torch.cat(base)
    values = d.regress(model.base,torch.cat(features),rx.cuda())
    probe = d.Recovery(copy.deepcopy(model).cpu(),d.KEYS[6],values).cuda()
    trial = probe(y[:8])
    torch.testing.assert_close(trial[:1],probe(y[:1]),rtol=.001,atol=.001)
    torch.testing.assert_close(model(y[:8]),d.directions.finish(model,z[:8].cuda(),y[:8]),
                               rtol=.0001,atol=.0001)
    if not torch.isfinite(trial).all() or not all(t.isfinite().all() for t in values):
        raise ValueError("Nonfinite projection")
    print("REAL_CHECKPOINT_NO_QUERY_PASS",side,parent,len(y),flush=True)
    with (ROOT/side/"source.pt").open("xb") as f:
        torch.save(dict(side=side,parent=parent,ids=q["ids"],y=q["y"],z=z,values=values),f)
    b.save(ROOT/side/"source.json",dict(side=side,parent=parent,observations=len(y),
                                      target_reads=0,U_label_reads=0,fold_counts=rx.bincount().tolist()))


def keys(group):
    return d.KEYS[2*group:2*group+2]


@torch.no_grad()
def fit(side,group,parent):
    teacher = teacher_for(side,parent)
    data = torch.load(str(ROOT/side/"source.pt"),map_location="cpu",weights_only=True,mmap=True)
    if (data["side"]!=side or data["parent"]!=parent or len(data["y"])!=832
            or not torch.equal(data["ids"],physical(side))):
        raise ValueError("Wrong calibrated basis")
    y,z = data["y"].cuda(),data["z"].cuda()
    for k in keys(group):
        start = time.monotonic()
        branch = copy.deepcopy(teacher)
        direction = d.PLANS[k][1]
        history = []
        if direction:
            history = d.directions.distill(branch.cuda(),direction,y,z)
        net = d.Recovery(branch.cpu(),k,data["values"],aligned=True).cuda()
        if not net(y[:8]).isfinite().all():
            raise ValueError("Nonfinite frozen student")
        folder = ROOT/side/k
        folder.mkdir()
        net.cpu()
        export(folder/"final.pt",net)
        meta = dict(**signature(side,k,parent),**stats(net),history=history,
                    names=["block1","block2","block3","block4"],trainable=0,
                    file_bytes=(folder/"final.pt").stat().st_size,
                    fit_seconds=time.monotonic()-start,peak_MiB=torch.cuda.max_memory_allocated()//2**20)
        validate(side,k,parent,meta)
        b.save(folder/"frozen.json",meta)
        print("FROZEN",side,k,meta["parameters"],round(meta["fit_seconds"],2),flush=True)


def tasks(parent):
    origin("wisig",parent)
    rows = []
    for side in ("lora","wisig"):
        def add(mode,key,deps,files):
            rows.append((side+"-"+mode+"-"+key,mode,[parent,mode,side,key],
                         [side+"-"+x for x in deps],[ROOT/side/f for f in files]))
        add("prepare","source",[],["source.json"])
        for g in range(8):
            group = keys(g)
            add("fit",str(g),["prepare-source"],[k+"/frozen.json" for k in group])
            add("predict",str(g),["fit-"+str(g)],[k+"/complete.json" for k in group])
            for k in group:
                add("score",k,["predict-"+str(g)],[k+"/paired.json"])
        add("score","pairs",["score-"+k for k in d.KEYS],["contrasts.json"])
    return rows


def memory(job,running):
    key,mode,args,deps,files = job
    return stage.gpu_choices((key,mode,args[1:],deps,files),running)


if __name__=="__main__":
    parent = sys.argv[1]
    if len(sys.argv)==2:
        dispatch(ROOT,tasks(parent),32,"dcr4_rank_run.py","dcr4_rank_run.py",set,memory)
    else:
        policy()
        mode,side,key = sys.argv[2:]
        origin(side,parent)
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
                g = int(key)
                models = {k:restore(side,k,parent).cuda() for k in keys(g)}
                stage.predict_group(side,g,models,ROOT,d.Recovery.prefix,d.Recovery.finish)
            else:
                raise ValueError("Invalid operation")
