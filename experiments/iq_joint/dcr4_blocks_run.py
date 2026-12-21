"""Stage C: distill a deeply pruned signal path from the selected A/B ancestor."""
import copy
import sys
import time
import torch

import bindings as b
import dcr4_blocks as d
import dcr4_front_run as prev
import sfx5_guard_run as stage
from fit import policy, export, load
from lcd6_shared_dispatch import dispatch
from lcf_prune_run import stats


ROOT = b.RUNS/"20261221-phase1-dcr4-blocks-wisig-lora-m32-r01"
SEED = 2026122195
STEPS = 384


def allowed(tc,ed):
    prev.allowed("edit",tc)
    if ed!="none" and ed not in prev.d.EDIT:
        raise ValueError("Invalid editor parent")


def origin(side,tc,ed):
    allowed(tc,ed)
    if side not in b.SIDES:
        raise ValueError("Invalid dataset")
    return (prev.parent_path(side,tc) if ed=="none" else prev.ROOTS["edit"]/side/ed)


def teacher_for(side,tc,ed):
    allowed(tc,ed)
    return (prev.teacher_for("edit",side,tc) if ed=="none" else prev.restore("edit",side,ed,tc))


def signature(side,k,tc,ed):
    return dict(side=side,key=k,parent=str(origin(side,tc,ed)/"final.pt"),
                parent_key=tc if ed=="none" else ed,tc_parent=tc,edit_parent=ed,
                plan=list(d.PLANS[k]),seed=SEED,steps=STEPS,calibration=832,
                target_reads=0,U_label_reads=0,f_updated=False)


def validate(side,k,tc,ed,obj):
    if any(obj.get(t)!=v for t,v in signature(side,k,tc,ed).items()):
        raise ValueError("Different ancestor or waveform fit")


def restore(side,k,tc,ed):
    folder = ROOT/side/k
    obj = b.read(folder/"frozen.json")
    validate(side,k,tc,ed,obj)
    net = load(folder/"final.pt",d.build(k,tc,ed,b.N[side])).eval().requires_grad_(False)
    if stats(net)["parameters"]!=obj["parameters"]:
        raise ValueError("Invalid student size")
    return net


def physical(side):
    ids = stage.r.bank.ids_for(side)
    return torch.cat([stage.bank.physical_ids(j,ids) for j in range(8)])


@torch.no_grad()
def prepare(side,tc,ed):
    model = teacher_for(side,tc,ed).cuda()
    # Use the same non-target cohort and exact physical ordering as the TC1 fits.
    folder = prev.ROOTS["tc"]/side
    q = torch.load(str(folder/"source.pt"),map_location="cpu",weights_only=True,mmap=True)
    info = b.read(folder/"source.json")
    if (q["side"]!=side or info["side"]!=side or info["parent"]!="DCR4"
            or info["target_reads"] or info["U_label_reads"] or info["seed"]!=prev.SEED
            or not torch.equal(q["ids"],physical(side)) or len(q["y"])!=832
            or q["parent"]!="DCR4" or q["ids"].unique().numel()!=2400):
        raise ValueError("Calibration assignment mismatch")
    y = q["y"].cuda()
    targets = d.teacher_outputs(model,y)
    probe = d.thin(copy.deepcopy(model),d.KEYS[-1])
    trial = probe(y[:8])
    torch.testing.assert_close(trial[:1],probe(y[:1]),rtol=.001,atol=.001)
    if not torch.isfinite(trial).all() or not torch.isfinite(model(y[:8])).all():
        raise ValueError("Invalid full recovery")
    with torch.enable_grad():
        params = list(d.updates(probe,d.KEYS[-1]).requires_grad_(True).parameters())
        loss = d.objective(probe,d.KEYS[-1],y[:4],{k:v[:4].cuda() for k,v in targets.items()})
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        if any(p.grad is not None for p in model.parameters()):
            raise ValueError("Changed teacher")
    print("REAL_CHECKPOINT_NO_QUERY_PASS",side,tc,ed,len(y),flush=True)
    with (ROOT/side/"source.pt").open("xb") as f:
        torch.save(dict(side=side,tc=tc,ed=ed,ids=q["ids"],y=q["y"],targets=targets),f)
    b.save(ROOT/side/"source.json",dict(side=side,tc=tc,ed=ed,observations=len(y),
                                       target_reads=0,U_label_reads=0))


def keys(group):
    return d.KEYS[2*group:2*group+2]


def fit(side,group,tc,ed):
    teacher = teacher_for(side,tc,ed)
    data = torch.load(str(ROOT/side/"source.pt"),map_location="cpu",weights_only=True,mmap=True)
    if (data["side"]!=side or data["tc"]!=tc or data["ed"]!=ed or len(data["y"])!=832
            or not torch.equal(data["ids"],physical(side))):
        raise ValueError("Wrong source or parent cache")
    y = data["y"].cuda()
    targets = {k:v.cuda() for k,v in data["targets"].items()}
    for k in keys(group):
        start = time.monotonic()
        net = d.thin(copy.deepcopy(teacher),k).cuda()
        history = d.distill(net,k,y,targets,SEED,STEPS)
        with torch.no_grad():
            if not net(y[:8]).isfinite().all():
                raise ValueError("Nonfinite frozen student")
        folder = ROOT/side/k
        folder.mkdir()
        net.cpu()
        export(folder/"final.pt",net)
        moved = sum(p.numel() for p in d.updates(net,k).parameters())
        meta = dict(**signature(side,k,tc,ed),**stats(net),history=history,
                    names=["waveform","gradient"],trainable=moved,
                    file_bytes=(folder/"final.pt").stat().st_size,
                    fit_seconds=time.monotonic()-start,peak_MiB=torch.cuda.max_memory_allocated()//2**20)
        validate(side,k,tc,ed,meta)
        b.save(folder/"frozen.json",meta)
        print("FROZEN",side,k,meta["parameters"],round(meta["fit_seconds"],2),flush=True)


def tasks(tc,ed):
    allowed(tc,ed)
    rows = []
    for side in ("lora","wisig"):
        def add(mode,key,deps,files):
            rows.append((side+"-"+mode+"-"+key,mode,[tc,ed,mode,side,key],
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


if __name__=="__main__":
    tc,ed = sys.argv[1:3]
    allowed(tc,ed)
    if len(sys.argv)==3:
        dispatch(ROOT,tasks(tc,ed),32,"dcr4_blocks_run.py","dcr4_blocks_run.py",set,prev.memory)
    else:
        policy()
        mode,side,key = sys.argv[3:]
        if side not in b.SIDES:
            raise ValueError("Invalid dataset")
        if mode=="score":
            from score_lcd6_shared import run
            run(side,key,ROOT,d.KEYS,controls=("SFX5",))
        else:
            if side=="wisig":
                import rx_run
                rx_run.bind()
            if mode=="prepare":
                prepare(side,tc,ed)
            elif mode=="fit":
                fit(side,int(key),tc,ed)
            elif mode=="predict":
                g = int(key)
                models = {k:restore(side,k,tc,ed).cuda() for k in keys(g)}
                stage.predict_group(side,g,models,ROOT,lambda net,y:None,lambda net,_,y:net(y))
            else:
                raise ValueError("Invalid operation")
