"""Sequential test-screen batches, immutable row exports, independent CPU scoring."""
import copy
import sys
import time
import torch

import bindings as b
import dcr4_front as d
import sfx5_curves_run as last
import sfx5_guard_run as stage
from sfx5_directions_run import calibration_rows
from lcd6_shared_dispatch import dispatch
from fit import load, export, policy
from lcf_prune_run import stats


ROOTS = {"tc":b.RUNS/"20261221-phase1-dcr4-tc1-wisig-lora-m32-r01",
         "edit":b.RUNS/"20261221-phase1-dcr4-edit-wisig-lora-m32-r01"}
KEYS = {"tc":d.TC,"edit":d.EDIT}
SEED = 2026122194


def allowed(phase,parent):
    if phase not in ROOTS or not (parent=="DCR4" or (phase=="edit" and parent in d.TC)):
        raise ValueError("Wrong batch or ancestry")


def parent_path(side,parent):
    if side not in b.SIDES:
        raise ValueError("Wrong dataset")
    return (last.ROOT if parent=="DCR4" else ROOTS["tc"])/side/parent


def counts(k,parent):
    # Each retained modal layer saves 257 parameters per removed hidden unit.
    # The local convolution is grouped in eight. A gated editor unit uses two rows.
    if k in d.TC:
        m,h,a,c,local,_,_ = d.spec(k)
        removed = (4-m)*165376 + m*(384-h)*257
        removed += 6*(512-a-c)*257 + 12*(128-local)*(16*15+1+128)
        return 13814787-removed
    u,v,_ = d.spec(k)
    base = 13814787 if parent=="DCR4" else counts(parent,"DCR4")
    return base-(4*(128-u)+2*(128-v))*(2*385+128)


def signature(phase,side,k,parent):
    allowed(phase,parent)
    if k not in KEYS[phase]:
        raise ValueError("Wrong stage")
    return dict(side=side,key=k,parent=str(parent_path(side,parent)/"final.pt"),
                parent_key=parent,plan=list(d.spec(k)),seed=SEED,steps=d.spec(k)[-1],
                calibration=832,target_reads=0,U_label_reads=0,f_updated=False)


def validate(phase,side,k,parent,obj):
    if (any(obj.get(t)!=v for t,v in signature(phase,side,k,parent).items())
            or obj["parameters"]!=counts(k,parent)):
        raise ValueError("Wrong parent, side or pruning plan")


def restore(phase,side,k,parent):
    path = ROOTS[phase]/side/k
    validate(phase,side,k,parent,b.read(path/"frozen.json"))
    return load(path/"final.pt",d.build(k,parent,b.N[side])).eval().requires_grad_(False)


def teacher_for(phase,side,parent):
    allowed(phase,parent)
    if parent=="DCR4":
        return last.restore(side,"DCR4","DGD0")
    return restore("tc",side,parent,"DCR4")


@torch.no_grad()
def prepare(phase,side,parent):
    teacher = teacher_for(phase,side,parent).cuda()
    root = ROOTS[phase]/side
    info = b.read(stage.bank.ROOT/side/"source.json")
    if (info["side"]!=side or info["packets"]!=2400 or info["source_observations"]!=31200
            or info["target_reads"] or info["U_label_reads"]):
        raise ValueError("Unverified U bank")
    ids = stage.r.bank.ids_for(side)
    gen = torch.Generator().manual_seed(SEED)
    rows,physical = [],[]
    for j in range(8):
        block = stage.bank.bank(side,j,ids)
        rows.append(block["data"]["y"][calibration_rows(gen)])
        physical.append(block["ids"])
    ids,y = torch.cat(physical),torch.cat(rows)
    if ids.unique().numel()!=2400 or len(y)!=832 or ids.min()<b.ROLES[side][0]:
        raise ValueError("Source identity or coverage")
    grams,x,z = d.collect(teacher,y.cuda(),phase=="tc")
    key = KEYS[phase][-1]
    sample = y[:8].cuda()
    thin = d.thin(copy.deepcopy(teacher).cpu(),key,grams).cuda()
    if phase=="tc":
        d.project(thin,d.modal_inputs(thin,sample),z[:8].cuda())
    output = thin(sample)
    torch.testing.assert_close(output[:1],thin(sample[:1]),atol=.001,rtol=.001)
    if not output.isfinite().all() or not teacher(sample).isfinite().all():
        raise ValueError("Invalid source replay")
    print("REAL_CHECKPOINT_NO_QUERY_PASS",side,parent,key,len(y),flush=True)
    with (root/"source.pt").open("xb") as f:
        torch.save(dict(side=side,parent=parent,ids=ids,grams=grams,x=x,z=z,y=y),f)
    b.save(root/"source.json",dict(side=side,parent=parent,seed=SEED,
                                  observations=len(y),target_reads=0,U_label_reads=0))


def group_keys(phase,g):
    return KEYS[phase][2*g:2*g+2]


def fit(phase,side,g,parent):
    root = ROOTS[phase]/side
    teacher = teacher_for(phase,side,parent)
    q = torch.load(str(root/"source.pt"),map_location="cpu",mmap=True,weights_only=True)
    ids = stage.r.bank.ids_for(side)
    if (q["side"]!=side or q["parent"]!=parent or len(q["y"])!=832
            or not torch.equal(q["ids"],torch.cat([stage.bank.physical_ids(j,ids) for j in range(8)]))):
        raise ValueError("Wrong calibration lineage")
    cache = q["grams"],q["x"].cuda(),q["z"].cuda()
    y = q["y"].cuda()
    ref = copy.deepcopy(teacher).cuda() if phase=="edit" else None
    for k in group_keys(phase,g):
        start = time.monotonic()
        net = d.thin(copy.deepcopy(teacher),k,cache[0]).cuda()
        history = d.fit(net,ref,k,cache,y,SEED)
        if not all(p.isfinite().all() for p in d.core(net).parameters()):
            raise ValueError("Nonfinite TC1 or editor")
        path = root/k
        path.mkdir()
        net.cpu()
        export(path/"final.pt",net)
        moved = sum(p.numel() for p in d.editable(net,k).parameters()) if history else 0
        meta = dict(**signature(phase,side,k,parent),**stats(net),history=history,
                    names=["alignment","gradient"],trainable=moved,
                    file_bytes=(path/"final.pt").stat().st_size,fit_seconds=time.monotonic()-start,
                    peak_MiB=torch.cuda.max_memory_allocated()//2**20)
        validate(phase,side,k,parent,meta)
        b.save(path/"frozen.json",meta)
        print("FROZEN",side,k,meta["parameters"],round(meta["fit_seconds"],2),flush=True)


def tasks(phase,parent):
    allowed(phase,parent)
    rows = []
    for side in ("lora","wisig"):
        def add(mode,key,deps,files):
            rows.append((side+"-"+mode+"-"+key,mode,[phase,parent,mode,side,key],
                         [side+"-"+x for x in deps],[ROOTS[phase]/side/f for f in files]))
        add("prepare","source",[],["source.json"])
        for g in range(8):
            keys = group_keys(phase,g)
            add("fit",str(g),["prepare-source"],[k+"/frozen.json" for k in keys])
            add("predict",str(g),["fit-"+str(g)],[k+"/complete.json" for k in keys])
            for k in keys:
                add("score",k,["predict-"+str(g)],[k+"/paired.json"])
        add("score","pairs",["score-"+k for k in KEYS[phase]],["contrasts.json"])
    return rows


def memory(job,running):
    key,mode,args,deps,files = job
    return stage.gpu_choices((key,mode,args[2:],deps,files),running)


if __name__=="__main__":
    phase,parent = sys.argv[1:3]
    allowed(phase,parent)
    if len(sys.argv)==3:
        dispatch(ROOTS[phase],tasks(phase,parent),32,"dcr4_front_run.py","dcr4_front_run.py",set,memory)
    else:
        policy()
        mode,side,key = sys.argv[3:]
        if side not in b.SIDES:
            raise ValueError("Invalid side")
        if mode=="score":
            from score_lcd6_shared import run
            run(side,key,ROOTS[phase],KEYS[phase],controls=("SFX5",))
        else:
            if side=="wisig":
                import rx_run
                rx_run.bind()
            if mode=="prepare":
                prepare(phase,side,parent)
            elif mode=="fit":
                fit(phase,side,int(key),parent)
            elif mode=="predict":
                g = int(key)
                models = {k:restore(phase,side,k,parent).cuda() for k in group_keys(phase,g)}
                stage.predict_group(side,g,models,ROOTS[phase],lambda net,y:None,
                                    lambda net,_,y:net(y))
            else:
                raise ValueError("Invalid operation")
