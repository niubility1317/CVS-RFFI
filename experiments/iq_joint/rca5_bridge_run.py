"""One RCA5 bridge stage, fixed 12-arm paired test screen and source-only replay."""
import sys
import time

import torch
from torch import nn

import bindings as b
import dcr4_rank_run as rank
import rca5_bridge as q
import twc_periodic_run as bank
import twc_shared_axial_recovery as concurrent
from fit import export,load,policy
from lcd6_shared_dispatch import dispatch
from sfx5_mobile import size

ROOT = b.RUNS/"20261222-phase1-rca5-bridge-wisig-lora-m24-r01"
SEED,STEPS = 2026122201,4800
PARAMETERS = dict(nre=9151744,edited=8514704,tc=7869520,cycle=3852312)


def signature(side,k):
    if side not in b.SIDES or k not in q.KEYS:
        raise ValueError("Unknown dataset or intermediate student")
    return dict(side=side,key=k,parent=str(rank.ROOT/side/"RCA5"/"final.pt"),parent_key="RCA5",
                recipe=list(q.CONFIG[k]),microbatches=2,seed=SEED,steps=STEPS,
                packets=4800,source_observations=62400,
                U_label_reads=0,target_reads=0,f_updated=False)


def validate(side,k,obj):
    expected = signature(side,k)
    if (any(obj.get(t)!=v for t,v in expected.items())
            or obj["parameters"]!=PARAMETERS[q.CONFIG[k][0]]):
        raise ValueError("Wrong RCA5 teacher, aperture, cut or budget")


def parent(side):
    model = rank.restore(side,"RCA5","ECA3")
    if size(model)["parameters"]!=12565827 or any(p.requires_grad for p in model.parameters()):
        raise ValueError("RCA5 must be frozen")
    return model


def restore(side,k):
    folder = ROOT/side/k
    meta = b.read(folder/"frozen.json")
    validate(side,k,meta)
    model = load(folder/"final.pt",q.Bridge(k,b.N[side])).eval().requires_grad_(False)
    if any(meta[t]!=v for t,v in size(model).items()):
        raise ValueError("Incorrect bridge state")
    return model


@torch.no_grad()
def supervise(teacher,reader,transform,side,y):
    result = q.teacher_taps(teacher,y)
    scores,h = b.forward(reader,transform(result["final"]),side)
    return dict(**result,teacher_scores=scores,teacher_feature=h.flatten(1))


def prepare(side):
    ids = bank.bank.r.bank.ids_for(side)
    assigned = torch.cat([bank.packet_ids(j,ids) for j in range(16)])
    if assigned.unique().numel()!=4800 or assigned.min()<b.ROLES[side][0]:
        raise ValueError("Invalid U packet assignment")
    src,clean,_ = bank.source_waves(side,8,ids)
    ix,pack = next(bank.bank.batches(torch.Generator().manual_seed(SEED)))
    y = src[ix[:26]].cuda()
    teacher = parent(side)
    torch.manual_seed(SEED)
    model = q.Bridge("BRG2",b.N[side],teacher).cuda()
    teacher.cuda()
    reader,exact,transform,guard = bank.first.frozen_reader(side)
    with torch.no_grad():
        data = dict(y=y,**supervise(teacher,reader,transform,side,y))
        data["clean_scores"] = b.forward(reader,transform(clean[pack[:26]].cuda()),side)[0]
        torch.testing.assert_close(data["nre"],teacher.prefix(y),atol=2.e-5,rtol=2.e-5)
        torch.testing.assert_close(data["final"],teacher(y),atol=2.e-5,rtol=2.e-5)
        z = model.finish(y,data)[0]
        torch.testing.assert_close(z[:1],model(y[:1]),atol=.001,rtol=.001)
        bank.decide(reader,exact(z[:4]),side)
    validate(side,"BRG2",dict(**signature(side,"BRG2"),**size(model)))
    aux = nn.Linear(64,128).cuda()
    loss,log = q.objective(model,"protect",aux,data,reader,transform,side,1.)
    loss.backward()
    active = [p for p in model.parameters() if p.requires_grad]+list(aux.parameters())
    norm = nn.utils.clip_grad_norm_(active,1.,error_if_nonfinite=True)
    if (not log.isfinite().all() or norm<=0 or any(p.grad is None for p in active)
            or any(p.grad is not None for p in teacher.parameters())):
        raise ValueError("Invalid student gradients or teacher update")
    guard.end_reader(reader)
    print("REAL_CHECKPOINT_NO_QUERY_PASS",side,size(model),float(norm),flush=True)
    b.save(ROOT/side/"source.json",dict(side=side,teacher=signature(side,"BRG2")["parent"],
           reserved_MiB=torch.cuda.max_memory_reserved()//2**20,packets=4800,source_observations=62400,
           target_reads=0,U_label_reads=0))


@torch.no_grad()
def extract(side,j):
    ids = bank.bank.r.bank.ids_for(side)
    y,x,physical = bank.source_waves(side,j,ids)
    if len(y)!=3900 or not torch.equal(physical,bank.packet_ids(j,ids)):
        raise ValueError("Invalid source observation order")
    teacher = parent(side).cuda()
    reader,_,transform,guard = bank.first.frozen_reader(side)
    n = 32 if side=="lora" else 128
    clean = torch.cat([b.forward(reader,transform(v.cuda()),side)[0].cpu() for v in x.split(n)])
    parts = []
    for v in y.split(n):
        out = supervise(teacher,reader,transform,side,v.cuda())
        parts.append({k:t.cpu() for k,t in out.items()})
    data = {k:torch.cat([p[k] for p in parts]) for k in parts[0]}
    guard.end_reader(reader)
    if (len(clean)!=300 or not clean.isfinite().all()
            or not all(len(t)==3900 and t.isfinite().all() for t in data.values())):
        raise ValueError("Incomplete RCA5 targets")
    with (ROOT/side/f"paired{j}.pt").open("xb") as f:
        torch.save(dict(side=side,shard=j,ids=physical,teacher=signature(side,q.KEYS[0])["parent"],
                        data=dict(y=y,**data),clean=clean),f)
    print("SOURCE",side,j,len(y),flush=True)


def source(side,j,ids):
    item = torch.load(str(ROOT/side/f"paired{j}.pt"),map_location="cpu",weights_only=True,mmap=True)
    if (item["side"]!=side or item["shard"]!=j or item["teacher"]!=signature(side,q.KEYS[0])["parent"]
            or not torch.equal(item["ids"],bank.packet_ids(j,ids))):
        raise ValueError("Wrong bridge cache or physical packet order")
    return item


def fit(side,k):
    start = time.monotonic()
    teacher = parent(side)
    torch.manual_seed(SEED)
    gen = torch.Generator().manual_seed(SEED)
    net = q.Bridge(k,b.N[side],teacher).cuda()
    aux = nn.Linear(64,128).cuda()
    active = [p for p in net.parameters() if p.requires_grad]+list(aux.parameters())
    opt = torch.optim.AdamW(active,lr=.0004,weight_decay=.001,fused=True)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.000008)
    cut,style = q.CONFIG[k]
    if style!="wave":
        reader,_,transform,guard = bank.first.frozen_reader(side)
    else:
        reader = transform = guard = None
    fields = ["y","base","cp","logits",cut,"precursor","final","features"]
    if reader is not None:
        fields += ["teacher_scores","teacher_feature"]
    ids = bank.bank.r.bank.ids_for(side)
    steps,history = 0,[]
    for _ in range(4):
        total = torch.zeros(len(q.NAMES),device="cuda")
        for j in torch.randperm(16,generator=gen).tolist():
            item = source(side,j,ids)
            for ix,pack in bank.bank.batches(gen):
                opt.zero_grad(set_to_none=True)
                for parity in (0,1):
                    at = ix[parity::2]
                    data = {name:item["data"][name][at].cuda() for name in fields}
                    if reader is not None:
                        data["clean_scores"] = item["clean"][pack[parity::2]].cuda()
                    loss,log = q.objective(net,style,aux,data,reader,transform,side,(steps+1)/STEPS)
                    (.5*loss).backward()
                    total[:-1] += .5*log
                total[-1] += nn.utils.clip_grad_norm_(active,1.,error_if_nonfinite=True)
                opt.step()
                schedule.step()
                steps += 1
                if steps in (1,10) or steps%150==0:
                    print("FIT",side,k,steps,float(loss.detach()),round(time.monotonic()-start,2),flush=True)
            del item
        if not total.isfinite().all():
            raise FloatingPointError("Nonfinite bridge losses")
        history.append((total/1200).tolist())
    if guard is not None:
        guard.end_reader(reader)
    if steps!=STEPS or any(p.grad is not None for p in teacher.parameters()):
        raise ValueError("Wrong budget or teacher update")
    dest = ROOT/side/k
    dest.mkdir()
    net.eval().requires_grad_(False).cpu()
    export(dest/"final.pt",net)
    meta = dict(**signature(side,k),**size(net),names=q.NAMES,history=history,
                trainable=sum(p.numel() for p in active),file_bytes=(dest/"final.pt").stat().st_size,
                fit_seconds=time.monotonic()-start,peak_MiB=torch.cuda.max_memory_allocated()//2**20)
    validate(side,k,meta)
    b.save(dest/"frozen.json",meta)
    print("FROZEN",side,k,steps,meta["parameters"],flush=True)


def tasks():
    rows = []
    for side in ("lora","wisig"):
        def add(mode,k,deps,files):
            rows.append((side+"-"+mode+"-"+k,mode,[mode,side,k],
                         [side+"-"+d for d in deps],[ROOT/side/f for f in files]))
        add("prepare","source",[],["source.json"])
        for j in range(16):
            add("fit","source"+str(j),["prepare-source"],[f"paired{j}.pt"])
        for k in q.KEYS:
            add("fit",k,["fit-source"+str(j) for j in range(16)],[k+"/frozen.json"])
            add("predict",k,["fit-"+k],[k+"/complete.json"])
            add("score",k,["predict-"+k],[k+"/paired.json"])
        add("score","pairs",["score-"+k for k in q.KEYS],["contrasts.json"])
    return rows


def required(stage,side):
    if stage=="prepare":
        return 4900 if side=="lora" else 3400
    if stage=="predict":
        return 5000 if side=="lora" else 3600
    peak = b.read(ROOT/side/"source.json")["reserved_MiB"]
    return max(4600 if side=="lora" else 3300,int(peak*1.15)+1800)


class Capacity:
    def __init__(self):
        self.since = {}

    def __call__(self,job,running):
        _,stage,(_,side,_),_,_ = job
        choices = bank.gpu_choices(job,running,budget=required,priority=concurrent,
                                   defer_pending=False)
        now = time.monotonic()
        key = (stage,side)
        last = self.since.get(key,{})
        self.since[key] = {g:last.get(g,now) for g in choices}
        return [g for g in choices if now-self.since[key][g]>=30]


if __name__=="__main__":
    if len(sys.argv)==1:
        dispatch(ROOT,tasks(),24,"rca5_bridge_run.py","rca5_bridge_run.py",set,Capacity())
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
            elif mode=="fit" and key.startswith("source"):
                extract(side,int(key[6:]))
            elif mode=="fit":
                fit(side,key)
            elif mode=="predict":
                bank.predict(side,key,root=ROOT,loader=restore)
            else:
                raise ValueError("Unknown operation")
