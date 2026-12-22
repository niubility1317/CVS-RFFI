"""Parallel first-stage alternatives with exact RCA5 decision reuse."""
import sys
import time

import torch
from torch import nn

import bindings as b
import rca5_bridge_run as base
import rca5_decision_bridge as q
from fit import export,load,policy
from lcd6_shared_dispatch import dispatch
from sfx5_mobile import size

ROOT = b.RUNS/"20261222-phase1-rca5-decision-bridge-wisig-lora-m24-r01"
SEED,STEPS = base.SEED,base.STEPS


def keys(group):
    if group not in range(4):
        raise ValueError("Unknown risk family")
    return q.KEYS[group*3:group*3+3]


def signature(side,k):
    if side not in b.SIDES or k not in q.KEYS:
        raise ValueError("Invalid decision bridge")
    return dict(side=side,key=k,parent=str(base.rank.ROOT/side/"RCA5"/"final.pt"),
                parent_key="RCA5",family=q.KEYS.index(k)//3,recipe=list(q.CONFIG[k]),
                microbatches=2,seed=SEED,steps=STEPS,packets=4800,source_observations=62400,
                U_label_reads=0,target_reads=0,f_updated=False)


def validate(side,k,obj):
    spec = signature(side,k)
    count = {"nre":10497364,"edited":9860324}[q.CONFIG[k][0]]
    if any(obj.get(t)!=v for t,v in spec.items()) or obj["parameters"]!=count:
        raise ValueError("Wrong teacher, gain, family or size")


def restore(side,k):
    folder = ROOT/side/k
    meta = b.read(folder/"frozen.json")
    validate(side,k,meta)
    net = load(folder/"final.pt",q.DecisionBridge(k,b.N[side])).eval().requires_grad_(False)
    if any(meta[t]!=v for t,v in size(net).items()):
        raise ValueError("Incorrect decision bridge export")
    return net


def prepare(side):
    ids = base.bank.bank.r.bank.ids_for(side)
    order = torch.cat([base.bank.packet_ids(j,ids) for j in range(16)])
    info = b.read(base.ROOT/side/"source.json")
    k = "BPD2"
    if (order.unique().numel()!=4800 or order.min()<b.ROLES[side][0]
            or info["side"]!=side or info["teacher"]!=signature(side,k)["parent"]
            or info["target_reads"] or info["U_label_reads"]):
        raise ValueError("Wrong RCA5 source")
    teacher = base.parent(side)
    torch.manual_seed(SEED)
    model = q.DecisionBridge(k,b.N[side],teacher).cuda()
    teacher.cuda()
    ix,_ = next(base.bank.bank.batches(torch.Generator().manual_seed(SEED)))
    raw = base.source(side,0,ids)["data"]
    data = {name:raw[name][ix[::2]].cuda() for name in ("y","nre","base","cp","features","logits")}
    y = data["y"]
    with torch.no_grad():
        risk = q.teacher_risk(teacher,y,data["nre"])
        data["risk"] = risk
        before = model.apply_decision(y,risk)
        torch.testing.assert_close(model.field(y,before),teacher.finish(data["nre"],y),
                                   atol=.0001,rtol=.0001)
        frozen = model.finish(y,data)[0]
        torch.testing.assert_close(frozen[:1],model(y[:1]),atol=.001,rtol=.001)
    validate(side,k,dict(**signature(side,k),**size(model)))
    aux = nn.Linear(64,128).cuda()
    loss,log = q.objective(model,"active",aux,data)
    loss.backward()
    active = [p for p in model.parameters() if p.requires_grad]+list(aux.parameters())
    norm = nn.utils.clip_grad_norm_(active,1.,error_if_nonfinite=True)
    if (not log.isfinite().all() or norm<=0 or any(p.grad is None for p in active)
            or any(p.grad is not None for p in teacher.parameters())):
        raise ValueError("Invalid risk gradients")
    print("REAL_CHECKPOINT_NO_QUERY_PASS",side,size(model),float(norm),flush=True)
    b.save(ROOT/side/"source.json",dict(side=side,teacher=signature(side,k)["parent"],
           reserved_MiB=torch.cuda.max_memory_reserved()//2**20,packets=4800,source_observations=62400,
           target_reads=0,U_label_reads=0))


@torch.no_grad()
def extract(side,j):
    ids = base.bank.bank.r.bank.ids_for(side)
    store = base.source(side,j,ids)
    v = store["data"]
    teacher = base.parent(side).cuda()
    batch = 32 if side=="lora" else 128
    risk = torch.cat([q.teacher_risk(teacher,y.cuda(),z.cuda()).cpu() for y,z in
                      zip(v["y"].split(batch),v["nre"].split(batch),strict=True)])
    if risk.shape!=v["y"].shape or len(risk)!=3900 or not risk.isfinite().all():
        raise ValueError("Incomplete teacher corrections")
    with (ROOT/side/f"risk{j}.pt").open("xb") as f:
        torch.save(dict(side=side,shard=j,teacher=store["teacher"],ids=store["ids"],risk=risk),f)
    print("SOURCE",side,j,len(risk),flush=True)


def source(side,j,ids):
    raw = base.source(side,j,ids)
    item = torch.load(str(ROOT/side/f"risk{j}.pt"),map_location="cpu",weights_only=True,mmap=True)
    if (item["side"]!=side or item["shard"]!=j or item["teacher"]!=raw["teacher"]
            or not torch.equal(item["ids"],raw["ids"])):
        raise ValueError("Risk replay mismatch")
    return dict(**raw["data"],risk=item["risk"])


def fit(side,group):
    start = time.monotonic()
    names = keys(group)
    teacher = base.parent(side)
    torch.manual_seed(SEED)
    gen = torch.Generator().manual_seed(SEED)
    net = q.DecisionBridge(names[0],b.N[side],teacher).cuda()
    aux = nn.Linear(64,128).cuda()
    params = [p for p in net.parameters() if p.requires_grad]+list(aux.parameters())
    opt = torch.optim.AdamW(params,lr=.0004,weight_decay=.001,fused=True)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.000008)
    cut,style,_ = q.CONFIG[names[0]]
    fields = {"y","nre","base","cp","features","logits","risk",cut}
    ids = base.bank.bank.r.bank.ids_for(side)
    steps,history = 0,[]
    for _ in range(4):
        total = torch.zeros(len(q.NAMES),device="cuda")
        for j in torch.randperm(16,generator=gen).tolist():
            store = source(side,j,ids)
            for ix,_ in base.bank.bank.batches(gen):
                opt.zero_grad(set_to_none=True)
                for parity in (0,1):
                    data = {name:store[name][ix[parity::2]].cuda() for name in fields}
                    loss,log = q.objective(net,style,aux,data)
                    (.5*loss).backward()
                    total[:-1] += .5*log
                total[-1] += nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
                opt.step()
                schedule.step()
                steps += 1
                if steps in (1,10) or steps%150==0:
                    print("FIT",side,group,steps,float(loss.detach()),round(time.monotonic()-start,2),flush=True)
            del store
        if not total.isfinite().all():
            raise FloatingPointError("Nonfinite loss")
        history.append((total/1200).tolist())
    if steps!=STEPS or any(p.grad is not None for p in teacher.parameters()):
        raise ValueError("Invalid budget or teacher update")
    net.eval().requires_grad_(False).cpu()
    elapsed = time.monotonic()-start
    for k in names:
        net.response_scale = q.CONFIG[k][2]
        dest = ROOT/side/k
        dest.mkdir()
        export(dest/"final.pt",net)
        meta = dict(**signature(side,k),**size(net),names=q.NAMES,history=history,
                    trainable=sum(p.numel() for p in params),file_bytes=(dest/"final.pt").stat().st_size,
                    fit_seconds=elapsed,peak_MiB=torch.cuda.max_memory_allocated()//2**20)
        validate(side,k,meta)
        b.save(dest/"frozen.json",meta)
        print("FROZEN",side,k,steps,net.response_scale,flush=True)


def tasks():
    rows = []
    for side in ("lora","wisig"):
        def add(mode,k,deps,files):
            rows.append((side+"-"+mode+"-"+k,mode,[mode,side,k],
                         [side+"-"+d for d in deps],[ROOT/side/f for f in files]))
        add("prepare","source",[],["source.json"])
        for j in range(16):
            add("fit","source"+str(j),["prepare-source"],[f"risk{j}.pt"])
        for group in range(4):
            suffix = "G"+str(group)
            add("fit",suffix,["fit-source"+str(j) for j in range(16)],
                [k+"/frozen.json" for k in keys(group)])
            for k in keys(group):
                add("predict",k,["fit-"+suffix],[k+"/complete.json"])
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
        choices = base.bank.gpu_choices(job,running,budget=required,priority=base,
                                        other_queues=(base.concurrent,),defer_pending=False)
        now = time.monotonic()
        key = (stage,side)
        last = self.since.get(key,{})
        self.since[key] = {g:last.get(g,now) for g in choices}
        return [g for g in choices if now-self.since[key][g]>=30]


if __name__=="__main__":
    if len(sys.argv)==1:
        dispatch(ROOT,tasks(),24,"rca5_decision_bridge_run.py","rca5_decision_bridge_run.py",set,Capacity())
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
            elif mode=="fit" and key.startswith("G"):
                fit(side,int(key[1:]))
            elif mode=="predict":
                base.bank.predict(side,key,root=ROOT,loader=restore)
            else:
                raise ValueError("Unknown operation")
