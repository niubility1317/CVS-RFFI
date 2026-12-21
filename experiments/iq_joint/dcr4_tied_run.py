"""Tied recovery coefficients. Cache their FP32 expansion for warm inference only."""
import copy
import sys
import time
import torch
from torch.nn.utils import parametrize

import bindings as b
import dcr4_tied as d
import dcr4_rank_run as prev
import sfx5_guard_run as stage
from fit import policy, export, load
from lcd6_shared_dispatch import dispatch
from lcf_prune_run import stats


ROOT = b.RUNS/"20261221-phase1-dcr4-tied-wisig-lora-m32-r01"


def origin(side,parent):
    if side not in b.SIDES or parent not in ("ECA3",*prev.d.KEYS):
        raise ValueError("Invalid side or ancestor")
    return prev.origin(side,parent) if parent=="ECA3" else prev.ROOT/side/parent


def teacher_for(side,parent):
    origin(side,parent)
    return (prev.teacher_for(side,parent) if parent=="ECA3" else
            prev.restore(side,parent,"ECA3"))


def signature(side,k,parent):
    return dict(side=side,key=k,parent=str(origin(side,parent)/"final.pt"),parent_key=parent,
                plan=list(d.PLANS[k]),steps=0,calibration=0,seed=2026122194,
                target_reads=0,U_label_reads=0,f_updated=False)


def validate(side,k,parent,obj):
    if any(obj.get(t)!=v for t,v in signature(side,k,parent).items()):
        raise ValueError("Different ancestor or codebook")


def restore(side,k,parent):
    folder = ROOT/side/k
    obj = b.read(folder/"frozen.json")
    validate(side,k,parent,obj)
    net = load(folder/"final.pt",d.build(k,parent,b.N[side])).eval().requires_grad_(False)
    if stats(net)["parameters"]!=obj["parameters"] or d.accounting(net)!=obj["sharing"]:
        raise ValueError("Invalid compressed state")
    return net


@torch.no_grad()
def prepare(side,parent):
    model = teacher_for(side,parent)
    folder = prev.prev.prev.ROOTS["tc"]/side
    info = b.read(folder/"source.json")
    q = torch.load(str(folder/"source.pt"),map_location="cpu",weights_only=True,mmap=True)
    if (q["side"]!=side or info["side"]!=side or info["parent"]!="DCR4"
            or info["target_reads"] or info["U_label_reads"] or info["seed"]!=2026122194
            or not torch.equal(q["ids"],prev.physical(side)) or len(q["y"])!=832
            or q["parent"]!="DCR4" or q["ids"].unique().numel()!=2400):
        raise ValueError("Wrong replay cache")
    y = q["y"][:8].clone()
    probe = d.tie(copy.deepcopy(model),d.KEYS[7],True)
    if d.accounting(probe)["expanded_parameters"]!=stats(model)["parameters"]:
        raise ValueError("Lost coefficients")
    trial = probe.cuda()(y.cuda())
    torch.testing.assert_close(trial[:1],probe(y[:1].cuda()),rtol=.001,atol=.001)
    if not trial.isfinite().all() or not model.cuda()(y.cuda()).isfinite().all():
        raise ValueError("Nonfinite source replay")
    print("REAL_CHECKPOINT_NO_QUERY_PASS",side,parent,len(y),flush=True)
    b.save(ROOT/side/"source.json",dict(side=side,parent=parent,observations=8,
                                      target_reads=0,U_label_reads=0,fit_observations=0))


def keys(group):
    return d.KEYS[2*group:2*group+2]


@torch.no_grad()
def fit(side,group,parent):
    teacher = teacher_for(side,parent)
    before = stats(teacher)
    for k in keys(group):
        start = time.monotonic()
        net = d.tie(copy.deepcopy(teacher),k,True)
        size = stats(net)
        accounting = d.accounting(net)
        if (size["state_bytes"]>=before["state_bytes"]
                or accounting["expanded_parameters"]!=before["parameters"]
                or not all(p.isfinite().all() for p in net.parameters())):
            raise ValueError("Invalid tied-weight export")
        folder = ROOT/side/k
        folder.mkdir()
        export(folder/"final.pt",net)
        meta = dict(**signature(side,k,parent),**size,history=[],names=[],trainable=0,
                    sharing=accounting,dense_state_bytes=before["state_bytes"],
                    file_bytes=(folder/"final.pt").stat().st_size,
                    fit_seconds=time.monotonic()-start,peak_MiB=0)
        validate(side,k,parent,meta)
        b.save(folder/"frozen.json",meta)
        print("FROZEN",side,k,meta["parameters"],meta["state_bytes"],flush=True)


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
        dispatch(ROOT,tasks(parent),32,"dcr4_tied_run.py","dcr4_tied_run.py",set,memory)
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
                # Match conventional load-once, repeated-inference deployment.
                # Cache is process-local, excluded from exports, included in GPU use.
                with parametrize.cached():
                    stage.predict_group(side,g,models,ROOT,lambda net,y:None,lambda net,_,y:net(y))
            else:
                raise ValueError("Invalid operation")
