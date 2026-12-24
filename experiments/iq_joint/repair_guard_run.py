"""Train four-state source transitions and protect already recovered judgments."""
import sys
import time
import numpy as np
import torch
import packet_choice_run as old
import repair_guard as q
from conditional_choice_run import source
import band_repair_run as dev
from band_repair_run import b, policy, export, load, size, direct, dispatch, large
from packet_choice_run import report as simple_report, EPOCHS, BATCH, STEPS, SEED

ROOT = b.RUNS/"20261224-phase1-iq-repairguard-wisig-lora-m8-r01"


def signature(side,k):
    obj = old.signature(side,old.q.KEYS[0])
    return dict(obj,key=k,recipe=list(q.CONFIG[k]),policy_data=str(old.ROOT/side/"policy_source.pt"))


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


def report(hits,choice,terms):
    results = simple_report(hits,choice)
    index = torch.arange(len(choice),device=choice.device)
    selected = hits[index,choice]
    status = q.state(hits)
    actual = torch.stack(((status<2)&selected,(status==2)&~selected,(status==3)&~selected),1)
    totals = actual.sum(0).tolist()
    if totals[0]!=results["gain"] or sum(totals[1:])!=results["harm"]:
        raise ValueError("Inconsistent transition counts")
    estimates = terms[index,:,(choice-1).clamp_min(0)]*(choice>0)[:,None]
    results.update(states=torch.bincount(status,minlength=4).tolist(),lost_repair=totals[1],
                   lost_both=totals[2],estimated=estimates.sum(0).tolist())
    return results


def fit_one(model,fold,x,hits,rx,smoke):
    train,held = torch.where(rx!=fold)[0],torch.where(rx==fold)[0]
    if len(train)!=26880 or len(held)!=6720:
        raise ValueError("Invalid receiver allocation")
    model.prior.copy_(q.rates(hits[train]))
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
            loss = q.objective(model(x[ix]),hits[ix],model.prior)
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
        values = torch.cat([model.effects(t) for t in x[held].split(256)])
        result = dict(fold=fold,history=history,prior=model.prior.tolist(),
                      held=report(hits[held],q.decision(values,q.KEYS[0],0.),values))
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
    values = net.measure(x)
    results = {}
    for k in q.KEYS:
        choices = q.decision(values,k,net.cutoff)
        results[k] = {v:report(hits[i::7],choices[i::7],values[i::7]) for i,v in enumerate(b.VIEWS)}
    return results


def fit(side,smoke=False):
    start = time.monotonic()
    net = initialize(side).cuda()
    x,hits,rx = source(side)
    if (rx.reshape(-1,7)!=rx[::7,None]).any() or not hits[::7,1].all():
        raise ValueError("Source clean slot or per-packet grouping changed")
    if smoke:
        fit_one(net.policies[0],0,x,hits,rx,True)
        _,_,waves = next(old.source(side))
        with torch.no_grad():
            sample = waves.flatten(0,1)[:24 if side=="lora" else 128]
            torch.testing.assert_close(q.describe(net.options(sample)),x[:len(sample)],atol=.003,rtol=.003)
            torch.testing.assert_close(net(sample[:4])[:1],net(sample[:1]),atol=.001,rtol=.001)
            for k in q.KEYS:
                net.key = k
                output = net(sample[:4])
                if not output.isfinite().all():
                    raise FloatingPointError("Invalid single-packet action")
        b.save(ROOT/side/"source.json",dict(side=side,parent=q.PARENT,target_reads=0,U_label_reads=0,
               reserved_MiB=torch.cuda.max_memory_reserved()//2**20))
        print("REAL_CHECKPOINT_NO_QUERY_PASS",side,flush=True)
        return
    oof = torch.full((len(hits),3,len(q.ACTIONS)-1),torch.nan,device=x.device)
    records = []
    for i,model in enumerate(net.policies):
        idx,values,record = fit_one(model,i,x,hits,rx,False)
        oof[idx] = values
        records.append(record)
        print("FIT",side,i,record["held"],flush=True)
    if not oof.isfinite().all():
        raise ValueError("Nonfinite out-of-fold risks")
    # Both constrained policies use the same neutral, source-only intervention floor.
    net.cutoff.copy_(q.threshold(q.utility(oof,False),hits))
    summary = {}
    for k in q.KEYS:
        chosen = q.decision(oof,k,net.cutoff)
        summary[k] = report(hits,chosen,oof)
        summary[k]["by_rx"] = [report(hits[rx==r],chosen[rx==r],oof[rx==r]) for r in range(q.FOLDS)]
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
        dispatch(ROOT,tasks(),2*len(q.KEYS),"repair_guard_run.py","repair_guard_run.py",set,dev.Capacity(required))
    else:
        policy()
        mode,side,key = sys.argv[1:]
        if [mode,side,key] not in [job[2] for job in tasks()]:
            raise ValueError("Unknown four-state job")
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
