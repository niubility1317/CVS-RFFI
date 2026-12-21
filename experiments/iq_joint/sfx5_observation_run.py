"""Distill SFX5 in the O7 reference frame with one student for both packet lengths."""
import sys
import time

import torch
from torch import nn

import bindings as b
import lcd6_shared_run as r
import sfx5_mobile_run as data
import sfx5_observation as o
from fit import policy,load,export
from frozen_guide_run import FrozenStudy
from lcd6_shared_dispatch import dispatch

ROOT = b.RUNS / "20261221-phase1-sfx5-observation-mobile-wisig-lora-m8-r01"
NAMES = (*data.NAMES[:-1],"context","gradient")


def signature(side,key):
    if side not in b.SIDES or key not in o.KEYS:
        raise ValueError("Unexpected arm")
    width,features,guide = o.CONFIG[key]
    return dict(side=side,key=key,parent=str(r.ROOT/side/"SFX5"/"final.pt"),
                seed=data.SEED,width=width,features=features,guide=guide,
                steps=data.STEPS,packets=2400,source_observations=31200,
                U_label_reads=0,target_reads=0,f_updated=False)


def validate(side,k,meta):
    if (any(meta.get(t)!=v for t,v in signature(side,k).items())
            or not 0<meta["parameters"]<=meta["real_scalars"]<1000000):
        raise ValueError("Observation student mismatch")


def inputs(q,ix,clean,features):
    batch = {k:t.index_select(0,ix).cuda() for k,t in q["data"].items()
             if features or k not in ("features","edits")}
    batch["clean"] = q["x"][clean].cuda()
    return batch


def prepare(side):
    source = b.read(data.ROOT/side/"source.json")
    expected = dict(side=side,packets=2400,source_observations=31200,target_reads=0,
                    teacher=str(r.ROOT/side/"SFX5"),U_label_reads=0)
    if any(source[t]!=v for t,v in expected.items()):
        raise ValueError("Bad source waveform lineage")
    model = data.parent(side)
    teacher = o.m.core(model).tc.prior.base
    q = data.bank(side,0,r.bank.ids_for(side))
    ix,clean = next(data.batches(torch.Generator().manual_seed(data.SEED)))
    batch = inputs(q,ix,clean,True)
    ref,exact,transform = b.get_reader(side)
    guard = FrozenStudy("FG04")
    guard.begin_reader(ref)
    for key in ("OMD2","OMD3"):
        net = o.Observer(key,teacher).cuda()
        dims = o.m.size(net)
        validate(side,key,dict(**signature(side,key),**dims))
        first,late,aux = o.trainable(net,True)
        with torch.no_grad():
            output = net(batch["y"])
            torch.testing.assert_close(output[:1],net(batch["y"][:1]),atol=.001,rtol=.001)
            r.decide(ref,exact(output),side)
        loss,log = o.objective(net,key,aux,batch,ref,transform,side,True,teacher.context.kernel.cuda())
        loss.backward()
        norm = nn.utils.clip_grad_norm_(first+late,1.,error_if_nonfinite=True)
        if not log.isfinite().all() or norm<=0 or any(p.grad is not None for p in teacher.parameters()):
            raise ValueError("Invalid student update")
        print("REAL_CHECKPOINT_NO_QUERY_PASS",side,key,dims,float(norm),flush=True)
        del net,aux,first,late,loss
    guard.end_reader(ref)
    b.save(ROOT/side/"source.json",dict(**source,reused_from=str(data.ROOT/side)))


def fit(side,k):
    start = time.monotonic()
    width,features,guide = o.CONFIG[k]
    teacher = o.m.core(data.parent(side)).tc.prior.base
    torch.manual_seed(data.SEED)
    gen = torch.Generator().manual_seed(data.SEED)
    net = o.Observer(k,teacher).cuda()
    hidden = teacher.context.kernel.cuda() if width and features else None
    first,late,aux = o.trainable(net,features)
    opt = torch.optim.AdamW([dict(params=first,lr=.00012),dict(params=late,lr=.0004)],
                             weight_decay=.001,fused=True)
    clock = torch.optim.lr_scheduler.CosineAnnealingLR(opt,data.STEPS,eta_min=.00001)
    reader = transform = None
    if guide:
        reader,_,transform = b.get_reader(side)
        guard = FrozenStudy("FG04")
        guard.begin_reader(reader)
    ids = r.bank.ids_for(side)
    steps,history = 0,[]
    for ep in range(data.EPOCHS):
        meter = torch.zeros(len(NAMES),device="cuda")
        for j in torch.randperm(8,generator=gen).tolist():
            q = data.bank(side,j,ids)
            for ix,clean in data.batches(gen):
                batch = inputs(q,ix,clean,features)
                opt.zero_grad(set_to_none=True)
                loss,log = o.objective(net,k,aux,batch,reader,transform,side,guide and ep>=2,hidden)
                loss.backward()
                norm = nn.utils.clip_grad_norm_(first+late,1.,error_if_nonfinite=True)
                if not log.isfinite().all():
                    raise FloatingPointError("Nonfinite observation loss")
                opt.step()
                clock.step()
                steps += 1
                meter += torch.cat((log,norm.view(1)))
                if steps in (1,10) or steps%300==0:
                    print("FIT",side,k,steps,log.tolist(),round(time.monotonic()-start,2),flush=True)
            del q
        history.append((meter/600).tolist())
    if steps!=data.STEPS:
        raise ValueError("Incomplete fit")
    if guide:
        guard.end_reader(reader)
    dest = ROOT/side/k
    dest.mkdir()
    net.eval().requires_grad_(False).cpu()
    export(dest/"final.pt",net)
    meta = dict(**signature(side,k),**o.m.size(net),file_bytes=(dest/"final.pt").stat().st_size,
                names=NAMES,history=history,trainable=sum(p.numel() for p in first+late),
                peak_MiB=torch.cuda.max_memory_allocated()//2**20,fit_seconds=time.monotonic()-start)
    validate(side,k,meta)
    b.save(dest/"frozen.json",meta)
    print("FROZEN",side,k,meta["parameters"],meta["real_scalars"],flush=True)


def tasks():
    rows = []
    for side in ("lora","wisig"):
        def add(stage,key,deps,files):
            name = stage+"-"+key
            rows.append((side+"-"+name,stage,[stage,side,key],[side+"-"+x for x in deps],
                         [ROOT/side/f for f in files]))
        add("prepare","source",[],["source.json"])
        for k in o.KEYS:
            add("fit",k,["prepare-source"],[k+"/frozen.json"])
            add("predict",k,["fit-"+k],[k+"/complete.json"])
            add("score",k,["predict-"+k],[k+"/paired.json"])
        add("score","pairs",["score-"+k for k in o.KEYS],["contrasts.json"])
    return rows


def occupied():
    return data.occupied() | {gpu for _,gpu in b.read(data.ROOT/"state.json")["running"].values()
                              if gpu is not None}


if __name__=="__main__":
    if len(sys.argv)==1:
        dispatch(ROOT,tasks(),8,"sfx5_observation_run.py","sfx5_observation_run.py",occupied)
    else:
        policy()
        stage,side,k = sys.argv[1:]
        if side not in b.SIDES:
            raise ValueError("Unknown source")
        if stage=="score":
            from score_lcd6_shared import run
            run(side,k,ROOT,o.KEYS,controls=("SFX5",))
        else:
            if side=="wisig":
                import rx_run
                rx_run.bind()
            if stage=="prepare":
                prepare(side)
            elif stage=="fit":
                fit(side,k)
            elif stage=="predict":
                dest = ROOT/side/k
                validate(side,k,b.read(dest/"frozen.json"))
                net = load(dest/"final.pt",o.Observer(k)).cuda().eval().requires_grad_(False)
                r.evaluate(side,k,dest,net,data.parent(side).cuda())
            else:
                raise ValueError("Invalid stage")
