"""Cross-fitted source selection with separate correction and damage risks."""
import sys
import time
import numpy as np
import torch
import packet_choice_run as old
import conditional_choice as q
import band_repair_run as dev
from band_repair_run import b, policy, export, load, size, direct, dispatch, large
from packet_choice_run import report, EPOCHS, BATCH, STEPS, SEED

ROOT = b.RUNS/"20261224-phase1-iq-conditionalchoice-wisig-lora-m4-r01"


def signature(side,k):
    obj = old.signature(side,old.q.KEYS[0])
    return dict(obj,key=k,recipe=[q.CONFIG[k]],policy_data=str(old.ROOT/side/"policy_source.pt"))


def restore(side,k):
    d = ROOT/side/k
    meta = b.read(d/"frozen.json")
    if (k not in q.KEYS or any(meta.get(t)!=v for t,v in signature(side,k).items())
            or meta["file_bytes"]!=(d/"final.pt").stat().st_size):
        raise ValueError("Wrong policy fit")
    core = large.q.Factor(q.PARENT,b.N[side])
    model = load(d/"final.pt",q.Recovery(k,core,b.N[side])).eval().requires_grad_(False)
    if any(meta[t]!=v for t,v in size(model).items()) or float(model.cutoff)!=meta["cutoff"]:
        raise ValueError("Wrong deployment state")
    return model


def initialize(side):
    template = old.initialize(side)
    torch.manual_seed(SEED)
    net = q.Recovery(q.KEYS[1],template.backbone,b.N[side])
    for m in ("cgr","rpa","rcf","fmc","nbd"):
        setattr(net,m,getattr(template,m))
    return net.eval()


def source(side):
    path = old.ROOT/side
    spec = b.read(path/old.q.KEYS[1]/"frozen.json")
    if any(spec.get(k)!=v for k,v in old.signature(side,old.q.KEYS[1]).items()):
        raise ValueError("Incompatible source experiments")
    item = torch.load(str(path/"policy_source.pt"),map_location="cpu",weights_only=True,mmap=True)
    x,_,_,_,hits,rx = item["data"]
    if (item["side"]!=side or item["actions"]!=q.ACTIONS or len(set(item["ids"]))!=4800
            or min(item["ids"])<b.ROLES[side][0] or x.shape!=(33600,7,256) or hits.shape!=(33600,7)
            or hits.dtype!=torch.bool or rx.shape!=(33600,) or torch.bincount(rx).tolist()!=[6720]*5
            or not torch.isfinite(x).all()):
        raise ValueError("Inconsistent side, packet set or source actions")
    return x.cuda(),hits.cuda(),rx.cuda()


def fit_one(model,fold,x,hits,rx,smoke):
    train,held = torch.where(rx!=fold)[0],torch.where(rx==fold)[0]
    model.error_rate.copy_((~hits[train,0]).float().mean())
    if not 0<model.error_rate<1:
        raise ValueError("Both reference outcomes are required")
    rng = torch.Generator().manual_seed(SEED+fold)
    model.train()
    opt = torch.optim.AdamW(model.parameters(),lr=.0006,weight_decay=.01,fused=True)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.00002)
    steps,history = 0,[]
    for _ in range(EPOCHS):
        total = torch.zeros((),device=x.device)
        for i in torch.randperm(len(train),generator=rng).split(BATCH):
            ix = train[i]
            opt.zero_grad(set_to_none=True)
            loss = q.objective(model(x[ix]),hits[ix],model.error_rate)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            if smoke and (norm<=0 or not loss.isfinite()):
                raise FloatingPointError("Invalid conditional gradients")
            opt.step()
            schedule.step()
            total += loss.detach()
            steps += 1
            if smoke:
                model.eval()
                return
        history.append(float(total/(STEPS//EPOCHS)))
    if steps!=STEPS or not np.isfinite(history).all():
        raise ValueError("Incomplete conditional fit")
    model.eval()
    with torch.no_grad():
        values = torch.cat([model.gains(t) for t in x[held].split(256)])
        result = dict(fold=fold,history=history,rate=float(model.error_rate),
                      held=report(hits[held],q.select(values,0.)))
        return held,values,result


@torch.no_grad()
def diagnose(side,net):
    ref,exact,_,guard = direct.bank.first.frozen_reader(side)
    ids = b.held_ids(side)
    if len(ids)!=300 or len(np.unique(ids))!=300:
        raise ValueError("Wrong independent population")
    clean = b.tensor(b.roles(side,"U_s")[0][ids])
    views = [clean/q.base.rms(clean)]
    for v in b.VIEWS[1:]:
        path = b.source_parent(side)/"R0"/(v+".npy")
        views.append(b.tensor(np.load(path,mmap_mode="r",allow_pickle=False)[:,0]))
    waves = torch.stack(views,1)
    batches = [old.extract(net,z,ref,exact,side) for z in waves.split(60)]
    x,_,_,_,hits = [torch.cat(t) for t in zip(*batches,strict=True)]
    guard.end_reader(ref)
    values = net.gain(x)
    results = {}
    for k in q.KEYS:
        choices = q.select(values,net.cutoff if q.CONFIG[k] else 0.)
        results[k] = {v:report(hits[i::7],choices[i::7]) for i,v in enumerate(b.VIEWS)}
    return results


def fit(side,smoke=False):
    start = time.monotonic()
    net = initialize(side).cuda()
    x,hits,rx = source(side)
    if smoke:
        fit_one(net.policies[0],0,x,hits,rx,True)
        _,_,waves = next(old.source(side))
        with torch.no_grad():
            sample = waves.flatten(0,1)[:24 if side=="lora" else 128]
            torch.testing.assert_close(q.describe(net.options(sample)),x[:len(sample)],atol=.003,rtol=.003)
            torch.testing.assert_close(net(sample[:4])[:1],net(sample[:1]),atol=.001,rtol=.001)
        b.save(ROOT/side/"source.json",dict(side=side,parent=q.PARENT,target_reads=0,U_label_reads=0,
               reserved_MiB=torch.cuda.max_memory_reserved()//2**20))
        print("REAL_CHECKPOINT_NO_QUERY_PASS",side,flush=True)
        return
    oof = torch.full((len(hits),len(q.ACTIONS)-1),torch.nan,device=x.device)
    records = []
    for i,model in enumerate(net.policies):
        idx,values,record = fit_one(model,i,x,hits,rx,False)
        oof[idx] = values
        records.append(record)
        print("FIT",side,i,record["held"],flush=True)
    net.cutoff.copy_(q.threshold(oof,hits))
    summary = {k:report(hits,q.select(oof,net.cutoff if q.CONFIG[k] else 0.)) for k in q.KEYS}
    elapsed = time.monotonic()-start
    net.eval().requires_grad_(False)
    diagnostics = diagnose(side,net)
    net.cpu()
    for k in q.KEYS:
        d = ROOT/side/k
        d.mkdir()
        export(d/"final.pt",net)
        b.save(d/"frozen.json",dict(**signature(side,k),**size(net),fit_seconds=elapsed,
                file_bytes=(d/"final.pt").stat().st_size,peak_MiB=torch.cuda.max_memory_reserved()//2**20,
                history=records,trainable=sum(p.numel() for p in net.policies.parameters()),
                source_calibration=summary[k],cutoff=float(net.cutoff)))
        b.save(d/"held.json",diagnostics[k])
        print("FROZEN",side,k,flush=True)


def predict(side):
    decisions = []
    class Recipe:
        group_keys = staticmethod(q.group_keys)
        @staticmethod
        def grouped(models,y):
            outputs,actions = q.grouped(models,y)
            decisions.append(torch.stack([actions[k] for k in q.KEYS],1).cpu())
            return outputs
    direct.predict(side,0,root=ROOT,recipe=Recipe,loader=restore)
    if len(decisions.pop(0))!=8:
        raise ValueError("Expected source replay before prediction")
    rows = torch.cat(decisions)
    if len(rows)!=7*(33600 if side=="wisig" else 6000):
        raise ValueError("Wrong development size")
    for i,k in enumerate(q.KEYS):
        b.save(ROOT/side/k/"usage.json",dict(actions=list(q.ACTIONS),
               counts=torch.bincount(rows[:,i],minlength=len(q.ACTIONS)).tolist()))


def tasks():
    jobs = []
    for side in ("lora","wisig"):
        def add(stage,k,deps,files):
            jobs.append((side+"-"+stage+"-"+k,stage,[stage,side,k],[side+"-"+s for s in deps],
                         [ROOT/side/f for f in files]))
        add("prepare","source",[],["source.json"])
        add("fit","G0",["prepare-source"],[k+"/frozen.json" for k in q.KEYS])
        add("predict","G0",["fit-G0"],[k+"/complete.json" for k in q.KEYS])
        for k in q.KEYS:
            add("score",k,["predict-G0"],[k+"/paired.json"])
    return jobs


def required(stage,side):
    if stage=="predict":
        return 6400 if side=="lora" else 4400
    return 7100 if side=="lora" else 3900


if __name__=="__main__":
    if len(sys.argv)==1:
        dispatch(ROOT,tasks(),2*len(q.KEYS),"conditional_choice_run.py","conditional_choice_run.py",set,dev.Capacity(required))
    else:
        policy()
        mode,side,key = sys.argv[1:]
        if side not in b.SIDES:
            raise ValueError("Wrong side")
        if mode=="score":
            dev.score_one(side,key,folder=ROOT,keys=q.KEYS)
        else:
            if side=="wisig":
                import rx_run
                rx_run.bind()
            if mode in ("prepare","fit"):
                fit(side,smoke=mode=="prepare")
            elif mode=="predict":
                predict(side)
            else:
                raise ValueError("Wrong task")
