"""Stage three: inherit one DGD version and distill frozen response contexts on source IQ."""
import sys
import time
import copy
import torch

import bindings as b
import sfx5_curves as d
import sfx5_directions_run as second
import sfx5_guard_run as stage
from fit import policy, load, export
from lcf_prune_run import stats
from lcd6_shared_dispatch import dispatch

ROOT = b.RUNS/"20261221-phase1-sfx5-curve-guard-wisig-lora-m24-r01"
SEED = 2026122193


def signature(side,k,parent):
    if side not in b.SIDES or parent not in second.d.KEYS:
        raise ValueError("Invalid source or DGD parent")
    a,h,epochs = d.CONFIG[k]
    return dict(side=side,key=k,parent=str(second.ROOT/side/parent/"final.pt"),
                parent_key=parent,widths=[a,h],seed=SEED,steps=epochs*100,
                calibration=31200,target_reads=0,U_label_reads=0,f_updated=False)


def expected(k,parent):
    a,h,_ = d.CONFIG[k]
    return second.expected(parent,"DCP1")-(64-a-h)*d.FOLDS*(2048+1+96)


def trainable(k):
    a,h,epochs = d.CONFIG[k]
    return d.FOLDS*((a+h)*2145+192) if epochs else 0


def validate(side,k,parent,obj):
    if (any(obj.get(t)!=v for t,v in signature(side,k,parent).items())
            or obj["parameters"]!=expected(k,parent) or obj["trainable"]!=trainable(k)):
        raise ValueError("Invalid parent, calibration, budget or widths")


def restore(side,k,parent):
    path = ROOT/side/k
    validate(side,k,parent,b.read(path/"frozen.json"))
    return load(path/"final.pt",d.build(parent,k,b.N[side])).eval().requires_grad_(False)


def source(side,j,ids):
    q = torch.load(str(stage.ROOT/side/f"policy{j}.pt"),map_location="cpu",mmap=True,weights_only=True)
    if (q["side"]!=side or q["index"]!=j or len(q["x"])!=3900 or
            not torch.equal(q["ids"],stage.bank.physical_ids(j,ids))):
        raise ValueError("Wrong source bank")
    # joint_response.design puts the 2048-D IQ feature before the policy inputs.
    return q["x"][:,:2048]


@torch.no_grad()
def prepare(side,parent):
    info = b.read(stage.ROOT/side/"source.json")
    ids = stage.r.bank.ids_for(side)
    physical = torch.cat([stage.bank.physical_ids(j,ids) for j in range(8)])
    if (info["side"]!=side or info["teacher"]!=str(stage.r.ROOT/side/"SFX5")
            or info["target_reads"] or info["U_label_reads"] or info["used"]!=2400
            or physical.unique().numel()!=2400 or physical.min()<b.ROLES[side][0]):
        raise ValueError("Unverified original source features")
    teacher = second.restore(side,parent,"DCP1").cuda()
    iq = torch.cat([source(side,j,ids) for j in range(8)]).cuda()
    rx = stage.source_rx().repeat(8).cuda()
    if iq.shape!=(31200,2048) or not iq.isfinite().all():
        raise ValueError("Invalid calibration data")
    gram,targets = d.calibrate(teacher,iq,rx)
    y = stage.bank.bank(side,0,ids)["data"]["y"][:8].cuda()
    trial = d.compress(copy.deepcopy(teacher).cpu(),d.KEYS[-1],gram).cuda()
    common = teacher.base.common(y)
    out = trial(y)
    torch.testing.assert_close(out,stage.d.finish(trial,common,y),atol=.0001,rtol=.0001)
    torch.testing.assert_close(out[:1],trial(y[:1]),atol=.001,rtol=.001)
    if not torch.isfinite(out).all() or not all(t.isfinite().all() for t in targets):
        raise ValueError("Nonfinite circuit")
    print("REAL_CHECKPOINT_NO_QUERY_PASS",side,parent,len(iq),flush=True)
    with (ROOT/side/"source.pt").open("xb") as f:
        torch.save(dict(side=side,parent=parent,ids=physical,iq=iq.cpu(),gram=gram,
                        targets=[z.cpu() for z in targets]),f)
    b.save(ROOT/side/"source.json",dict(side=side,parent=parent,calibration=len(iq),
                                      target_reads=0,U_label_reads=0))


def fit(side,group,parent):
    teacher = second.restore(side,parent,"DCP1")
    q = torch.load(ROOT/side/"source.pt",map_location="cpu",weights_only=True)
    ids = stage.r.bank.ids_for(side)
    if (q["side"]!=side or q["parent"]!=parent or len(q["iq"])!=31200
            or not torch.equal(q["ids"],torch.cat([stage.bank.physical_ids(j,ids) for j in range(8)]))):
        raise ValueError("Wrong calibration or parent")
    iq,rx = q["iq"].cuda(),stage.source_rx().repeat(8).cuda()
    targets = [z.cuda() for z in q["targets"]]
    for k in d.GROUPS[group]:
        start = time.monotonic()
        net = d.compress(copy.deepcopy(teacher),k,q["gram"]).cuda()
        epochs = d.CONFIG[k][2]
        history = d.distill(net,iq,rx,targets,epochs,SEED) if epochs else []
        path = ROOT/side/k
        path.mkdir()
        net.eval().requires_grad_(False).cpu()
        export(path/"final.pt",net)
        actual = sum(p.numel() for p in d.contexts(net).parameters()) if epochs else 0
        meta = dict(**signature(side,k,parent),**stats(net),history=history,
                    names=["natural","hard","gradient"],trainable=actual,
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
    if parent not in second.d.KEYS:
        raise ValueError("Not an eligible second-batch architecture")
    if len(sys.argv)==2:
        dispatch(ROOT,tasks(parent),24,"sfx5_curves_run.py","sfx5_curves_run.py",set,memory)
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
                stage.predict_group(side,group,models,ROOT,lambda net,y:net.base.common(y),stage.d.finish)
            else:
                raise ValueError("Unknown operation")
