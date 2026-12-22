"""Distill a compact alignment head from the frozen TWC3 source replay and evaluate every row."""
import sys
from functools import partial
import torch
from torch import nn

import bindings as b
from cycle_posterior import RANK
import twc_timing as q
import twc_local_projection_run as previous
import twc_periodic_run as prev
from fit import load,policy
from lcd6_shared_dispatch import dispatch

ROOT = b.RUNS/"20261222-phase1-twc3-timing-distill-wisig-lora-m24-r01"
SEED,STEPS = prev.SEED,prev.STEPS


def signature(side,k):
    if side not in b.SIDES or k not in q.KEYS:
        raise ValueError("Unknown dataset or student")
    return dict(side=side,key=k,parent=str(prev.coded.ROOT/side/"TWC3"/"final.pt"),
                parent_key="TWC3",recipe=list(q.CONFIG[k]),microbatches=2,seed=SEED,steps=STEPS,
                packets=4800,source_observations=62400,
                U_label_reads=0,target_reads=0,f_updated=False)


def validate(side,k,obj):
    spec = signature(side,k)
    count = 578011+142176*(spec["recipe"][0]==96)+91008*(spec["recipe"][1]==4)
    if (any(obj.get(t)!=v for t,v in spec.items())
            or obj["parameters"]!=count
            or obj["real_scalars"]!=count+{"wisig":152160,"lora":168576}[side]):
        raise ValueError("Wrong teacher, dataset, geometry or budget")


def restore(side,k):
    folder = ROOT/side/k
    validate(side,k,b.read(folder/"frozen.json"))
    return load(folder/"final.pt",q.TimingStudent(k,b.N[side])).eval().requires_grad_(False)


def prepare(side,*,root=ROOT,recipe=q,factory=q.TimingStudent,metadata=signature,check=validate):
    ids = prev.bank.r.bank.ids_for(side)
    assigned = torch.cat([prev.packet_ids(j,ids) for j in range(16)])
    info = b.read(prev.ROOT/side/"source.json")
    if (assigned.unique().numel()!=4800 or assigned.min()<b.ROLES[side][0]
            or info["side"]!=side or info["target_reads"] or info["U_label_reads"]
            or info["teacher"]!=metadata(side,recipe.KEYS[0])["parent"]):
        raise ValueError("Wrong source allocation")
    obj = prev.source(side,0,ids)
    ix,pack = next(prev.bank.batches(torch.Generator().manual_seed(SEED)))
    data = {name:v[ix].cuda() for name,v in obj["data"].items()}
    data["clean_scores"] = obj["clean"][pack].cuda()
    data["paired_iq"] = obj["data"]["y"][3600+pack].cuda()
    teacher = prev.parent(side,obj["data"]["y"][ix[:2]])
    reader,exact,transform,guard = prev.first.frozen_reader(side)
    torch.manual_seed(SEED)
    k = recipe.KEYS[-1]
    model = factory(k,b.N[side],prev.features.core(teacher).tc.prior).cuda()
    code = torch.eye(RANK,device="cuda",dtype=torch.complex64)
    torch.testing.assert_close(model.frame.analysis(model.frame.synthesis(code)),code,
                               atol=.0001,rtol=.0001)
    aux = nn.Linear(64,128).cuda()
    early,late = recipe.groups(model)
    check(side,k,dict(**metadata(side,k),**prev.features.size(model)))
    if any(t.endswith(".codes") for t in model.state_dict()):
        raise ValueError("Unexpected teacher indices")
    with torch.no_grad():
        y = data["y"][:8]
        estimate = model.details(y,*model.observe(y))[0]
        torch.testing.assert_close(model(y[:1]),estimate[:1],rtol=.001,atol=.001)
        prev.decide(reader,exact(estimate[:4]),side)
    loss,log = recipe.accumulate(model,k,aux,data,reader,transform,side,1.)
    params = early+late+list(aux.parameters())
    norm = nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
    if (not log.isfinite().all() or norm<=0 or any(p.grad is None for p in params)
            or any(p.grad is not None for p in teacher.parameters())):
        raise ValueError("Invalid source gradients or teacher change")
    guard.end_reader(reader)
    print("REAL_CHECKPOINT_NO_QUERY_PASS",side,prev.features.size(model),float(norm),flush=True)
    b.save(root/side/"source.json",dict(side=side,teacher=info["teacher"],packets=4800,
           source_observations=62400,U_label_reads=0,target_reads=0,
           retained=model.retained,reserved_MiB=torch.cuda.max_memory_reserved()//2**20))


def tasks(*,root=ROOT,keys=q.KEYS):
    out = []
    for side in ("lora","wisig"):
        def add(mode,key,deps,files):
            out.append((side+"-"+mode+"-"+key,mode,[mode,side,key],
                        [side+"-"+dep for dep in deps],[root/side/t for t in files]))
        add("prepare","source",[],["source.json"])
        for k in keys:
            add("fit",k,["prepare-source"],[k+"/frozen.json"])
            add("predict",k,["fit-"+k],[k+"/complete.json"])
            add("score",k,["predict-"+k],[k+"/paired.json"])
        add("score","pairs",["score-"+k for k in keys],["contrasts.json"])
    return out


def required(stage,side):
    if stage=="prepare":
        return 7600 if side=="lora" else 3000
    if stage=="predict":
        return 4800 if side=="lora" else 3000
    reserved = b.read(ROOT/side/"source.json")["reserved_MiB"]
    return max(4800 if side=="lora" else 2200,int(reserved*1.12)+850)


if __name__=="__main__":
    if len(sys.argv)==1:
        dispatch(ROOT,tasks(),24,"twc_timing_run.py","twc_timing_run.py",set,
                 partial(prev.gpu_choices,budget=required,priority=previous))
    else:
        policy()
        mode,side,key = sys.argv[1:]
        if side not in b.SIDES:
            raise ValueError("Wrong dataset")
        if mode=="score":
            from score_lcd6_shared import run
            run(side,key,ROOT,q.KEYS,controls=("SFX5",))
        else:
            if side=="wisig":
                import rx_run
                rx_run.bind()
            if mode=="prepare":
                prepare(side)
            elif mode=="fit":
                prev.fit(side,key,root=ROOT,factory=q.TimingStudent,recipe=q,with_modes=True,accumulate=q.accumulate,
                         signature=signature,validate=validate)
            elif mode=="predict":
                prev.predict(side,key,root=ROOT,loader=restore)
            else:
                raise ValueError("Unknown operation")
