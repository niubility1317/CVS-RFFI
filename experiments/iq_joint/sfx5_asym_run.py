"""Uniform SFX5 pruning schedule, native IQ at both boundaries and no test-time teacher."""
import copy
import sys
import time

import torch
from torch import nn

import bindings as b
import lcd6_shared_run as r
import sfx5_asym as a
from fit import export, load, policy
from frozen_guide_run import FrozenStudy
from lcd6_shared_dispatch import dispatch
from lcf_prune_run import stats

ROOT = b.RUNS / "20261221-phase1-sfx5-asymmetric-wisig-lora-m18-r01"
SEED = 2026122177
STEPS = 1200
PARAMS = dict(zip(a.BUDGETS,(13126016,10796880,8314312),strict=True))
NAMES = ((),("loss","prior","TC1","edit","fusion","latent","detail","norm"),
         ("loss","risk","injury","wave","clean","unstable","norm"))


def parent(side):
    path = r.ROOT/side/"SFX5"
    info = b.read(path/"frozen.json")
    r.validate(side,"SFX5",info)
    if info["parameters"]!=14104000 or info["file_bytes"]!=(path/"final.pt").stat().st_size:
        raise ValueError("Unexpected SFX5 export")
    return load(path/"final.pt",a.m.build("SFX5",b.N[side])).requires_grad_(False).eval()


def signature(side,key):
    if side not in b.SIDES or key not in a.KEYS:
        raise ValueError("Unknown side or arm")
    tier,stage = a.CONFIG[key]
    source = r.ROOT/side/"SFX5" if stage==0 else ROOT/side/a.KEYS[a.KEYS.index(key)-1]
    return dict(key=key,side=side,seed=SEED,parent=str(source/"final.pt"),budget=tier,stage=stage,
                widths=list(a.BUDGETS[tier]),steps=stage*STEPS,target_reads=0,U_label_reads=0,f_updated=False)


def validate(side,key,meta):
    if any(meta.get(k)!=v for k,v in signature(side,key).items()) or meta["parameters"]!=PARAMS[meta["budget"]]:
        raise ValueError("Invalid side, stage, pruning widths or training source")


def student(side,key):
    path = ROOT/side/key
    validate(side,key,b.read(path/"frozen.json"))
    return load(path/"final.pt",a.skeleton(key,b.N[side])).eval().requires_grad_(False)


def freeze(side,key,net,start,history,trainable):
    path = ROOT/side/key
    path.mkdir()
    net.eval().requires_grad_(False).cpu()
    export(path/"final.pt",net)
    meta = dict(**signature(side,key),**stats(net),history=history,names=NAMES[a.CONFIG[key][1]],
                file_bytes=(path/"final.pt").stat().st_size,trainable=trainable,
                peak_MiB=torch.cuda.max_memory_allocated()//2**20,fit_seconds=time.monotonic()-start)
    validate(side,key,meta)
    b.save(path/"frozen.json",meta)
    print("FROZEN",side,key,meta["parameters"],round(meta["fit_seconds"],2),flush=True)


def data(side,j,ids):
    ix = r.bank.schedule(True,0,j)[0]
    return r.read_bank(side,j,r.bank.pieces(ids[j])[ix])


def take(q,ix):
    return {k:q["data"][k].index_select(0,ix).cuda() for k in
            ("y","a","terms","weights","logits","state","edits","hidden")}


def smoke(side,net,teacher,q):
    y = q["data"]["y"][:8].cuda()
    with torch.no_grad():
        output = net(y)
        if not output.isfinite().all():
            raise FloatingPointError("Nonfinite pruned recovery")
        torch.testing.assert_close(output[:1],net(y[:1]),rtol=.001,atol=.001)
    a.train_layers(net,"max")
    aux = nn.Linear(128,480).cuda()
    loss,_ = a.front_loss(a.core(net),a.core(teacher),aux,take(q,torch.arange(8)),"max")
    loss.backward()
    learn = [p for p in net.parameters() if p.requires_grad]
    norm = nn.utils.clip_grad_norm_(learn,1.,error_if_nonfinite=True)
    if norm<=0 or any(p.grad is None for p in learn):
        raise ValueError("No gradient on a pruned front channel")
    net.requires_grad_(False).zero_grad(set_to_none=True)
    net.field.requires_grad_(True)
    ref,exact,transform = b.get_reader(side)
    guard = FrozenStudy("FG04")
    guard.begin_reader(ref)
    ix,clean = next(r.batches(torch.Generator().manual_seed(SEED)))
    y = q["data"]["y"][ix].cuda()
    with torch.no_grad():
        anchor = net.base(y)
        before = net.field(y,anchor)
        r.decide(ref,exact(before),side)
    loss,_ = a.guide_loss(net,side,ref,transform,y,anchor,before,q["clean"][clean].cuda())
    loss.backward()
    norm2 = nn.utils.clip_grad_norm_(net.field.parameters(),1.,error_if_nonfinite=True)
    if norm2<=0 or not loss.isfinite():
        raise ValueError("No output guidance")
    guard.end_reader(ref)
    print("REAL_CHECKPOINT_NO_QUERY_PASS",side,float(norm),float(norm2),flush=True)


def prepare(side):
    start = time.monotonic()
    torch.manual_seed(SEED)
    teacher = parent(side).cuda()
    ids = r.bank.ids_for(side)
    q = data(side,0,ids)
    def signals():
        gen = torch.Generator().manual_seed(SEED)
        for j in range(8):
            source = data(side,j,ids)
            batches = r.batches(gen)
            for _ in range(4):
                ix,_ = next(batches)
                yield source["data"]["y"][ix].cuda()
    moments = a.collect(teacher,signals())
    print("CALIBRATED",side,len(moments),flush=True)
    cpu = copy.deepcopy(teacher).cpu()
    for key in reversed(a.KEYS[::3]):
        model = a.prune(copy.deepcopy(cpu),a.CONFIG[key][0],moments)
        if key==a.KEYS[-3]:
            smoke(side,copy.deepcopy(model).cuda(),teacher,q)
        with torch.no_grad():
            y = q["data"]["y"][:8].cuda()
            result = model.cuda()(y)
            if not result.isfinite().all():
                raise FloatingPointError("Invalid export")
        freeze(side,key,model,start,[],0)
    b.save(ROOT/side/"source.json",dict(side=side,calibration_observations=832,layers=len(moments),
           target_reads=0,U_label_reads=0,cache=str(r.CACHE/side),teacher=str(r.ROOT/side/"SFX5")))


def fit(side,key):
    start = time.monotonic()
    tier,stage = a.CONFIG[key]
    if stage not in (1,2):
        raise ValueError("Not a trainable arm")
    net = student(side,a.KEYS[a.KEYS.index(key)-1]).cuda()
    torch.manual_seed(SEED)
    generator = torch.Generator().manual_seed(SEED)
    if stage==1:
        teacher = a.core(parent(side)).cuda()
        aux = nn.Linear(128,480).cuda()
        params = a.train_layers(net,tier)+list(aux.parameters())
        lr = .00012
    else:
        ref,_,project = b.get_reader(side)
        guard = FrozenStudy("FG04")
        guard.begin_reader(ref)
        frozen_field = copy.deepcopy(net.field).eval().requires_grad_(False)
        params = list(net.field.requires_grad_(True).parameters())
        lr = .00005
    opt = torch.optim.AdamW(params,lr=lr,weight_decay=.001,fused=True)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=lr*.05)
    ids = r.bank.ids_for(side)
    history,cache,steps = [],{},0
    for epoch in range(2):
        sums = torch.zeros(len(NAMES[stage]),device="cuda")
        for j in torch.randperm(8,generator=generator).tolist():
            if stage==1 or epoch==0:
                q = data(side,j,ids)
            if stage==2 and epoch==0:
                waves = q["data"]["y"]
                with torch.no_grad():
                    output = []
                    for wave in waves.split(32 if side=="lora" else 128):
                        y = wave.cuda()
                        base = net.base(y)
                        output.append(base.cpu())
                    # Always use the pre-update field as the reference for every shard.
                    anchor = torch.cat(output)
                    original = torch.cat([frozen_field(t.cuda(),h.cuda()).cpu()
                                          for t,h in zip(waves.split(32),anchor.split(32),strict=True)])
                    cache[j] = (waves,anchor,original,q["clean"])
                    print("BASE_CACHE",side,key,j,len(original),round(time.monotonic()-start,1),flush=True)
            for ix,clean in r.batches(generator):
                opt.zero_grad(set_to_none=True)
                if stage==1:
                    loss,log = a.front_loss(a.core(net),teacher,aux,take(q,ix),tier)
                else:
                    waves,anchor,original,x = cache[j]
                    loss,log = a.guide_loss(net,side,ref,project,waves[ix].cuda(),anchor[ix].cuda(),
                                            original[ix].cuda(),x[clean].cuda())
                if not log.isfinite().all():
                    raise FloatingPointError("Nonfinite training objective")
                loss.backward()
                norm = nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
                opt.step()
                schedule.step()
                steps += 1
                sums += torch.cat((log,norm.view(1)))
                if steps in (1,10) or steps%150==0:
                    print("FIT",side,key,steps,float(loss.detach()),float(norm),round(time.monotonic()-start,1),flush=True)
        history.append((sums/600).tolist())
    if steps!=STEPS:
        raise ValueError("Incomplete training")
    if stage==2:
        guard.end_reader(ref)
    freeze(side,key,net,start,history,sum(p.numel() for p in params))


def tasks():
    out = []
    for side in ("lora","wisig"):
        def add(name,mode,k,after,files):
            out.append((side+"-"+name,mode,[mode,side,k],[side+"-"+v for v in after],
                        [ROOT/side/f for f in files]))
        add("prepare","prepare","all",[],["source.json"])
        for i,k in enumerate(a.KEYS):
            previous = "prepare" if i%3==0 else "fit-"+a.KEYS[i-1]
            if i%3:
                add("fit-"+k,"fit",k,[previous],[k+"/frozen.json"])
            add("predict-"+k,"predict",k,["fit-"+k] if i%3 else [previous],[k+"/complete.json"])
            add("score-"+k,"score",k,["predict-"+k],[k+"/paired.json"])
        add("score-pairs","score","pairs",["score-"+k for k in a.KEYS],["contrasts.json"])
    return out


def main():
    if len(sys.argv)==1:
        dispatch(ROOT,tasks(),18,"sfx5_asym_run.py","sfx5_asym_run.py",set)
        return
    policy()
    stage,side,key = sys.argv[1:]
    if side not in b.SIDES:
        raise ValueError("Unknown data source")
    if stage=="score":
        from score_lcd6_shared import run
        run(side,key,ROOT,a.KEYS,controls=("SFX5",))
        return
    if side=="wisig":
        import rx_run
        rx_run.bind()
    if stage=="prepare":
        prepare(side)
    elif stage=="fit":
        fit(side,key)
    elif stage=="predict":
        r.evaluate(side,key,ROOT/side/key,student(side,key).cuda(),parent(side).cuda())
    else:
        raise ValueError("Unknown task")


if __name__=="__main__":
    main()
