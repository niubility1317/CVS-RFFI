"""Fixed dual-sided cycle-field study. Source training and independent scoring."""
import os
import sys
import time
import numpy as np
import torch
import band_repair_run as dev
import btl1_residual_run as bank
from band_repair_run import b, policy, export, load, size, direct, dispatch, large
from predict import decide

STUDY = os.environ.get("CYCLE_STUDY","CGR")
if STUDY=="CGR":
    import cycle_field as q
    ROOT = b.RUNS/"20261224-phase1-iq-cyclefield-wisig-lora-m16-r01"
elif STUDY=="RPA":
    import ramp_field as q
    ROOT = b.RUNS/"20261224-phase1-iq-rampfield-wisig-lora-m16-r01"
elif STUDY=="NLM":
    import peer_cycle as q
    import probe_views
    ROOT = b.RUNS/"20261227-phase1-iq-peercycle-wisig-lora-m8-r01"
elif STUDY=="XCH":
    import crossview_cycle as q
    import probe_views
    ROOT = b.RUNS/"20261227-phase1-iq-crossview-wisig-lora-m8-r01"
elif STUDY=="MGD":
    import multi_guide as q
    import probe_views
    from reader_transfer_run import readers,order,SEEDS
    from frozen_guide_run import FrozenStudy
    ROOT = b.RUNS/"20261227-phase1-iq-dualguide-wisig-lora-m8-r01"
else:
    raise ValueError("Unknown cycle-field study")
SEED,STEPS = 2026122401,4800
PAIRED_READOUT = STUDY in ("NLM","XCH","MGD")


def signature(side,k):
    if k not in q.KEYS:
        raise ValueError("Wrong training objective")
    if PAIRED_READOUT:
        direct_key = q.group_keys(int(q.CONFIG[k][0]))[-1]
        extra = {}
        if STUDY=="MGD":
            seeds = [SEEDS[i] for i in order(side)]
            extra = dict(guides=seeds[:2],diagnostic_only=seeds[-1])
        return dict(side=side,key=k,recipe=list(q.CONFIG[k]),parent_key=q.PARENT,
                    parent=str(large.ROOT/side/q.PARENT/"final.pt"),seed=SEED,
                    packets=4800,source_observations=62400,noise_pairs=28800,
                    target_reads=0,U_label_reads=0,f_updated=False,steps=STEPS,
                    new_steps=STEPS if k==direct_key else 0,fit_key=direct_key,
                    forwards=5 if q.CONFIG[k][1] else 1,**extra)
    return dict(side=side,key=k,recipe=list(q.CONFIG[k]),parent_key=q.PARENT,
                parent=str(large.ROOT/side/q.PARENT/"final.pt"),seed=SEED,
                packets=4800,source_observations=62400,noise_pairs=28800,
                target_reads=0,U_label_reads=0,f_updated=False,steps=STEPS,
                new_steps=STEPS if k in (q.KEYS[3],q.KEYS[7]) else 0)


def restore(side,k):
    path = ROOT/side/k
    meta = b.read(path/"frozen.json")
    if (any(meta.get(t)!=v for t,v in signature(side,k).items())
            or meta["file_bytes"]!=(path/"final.pt").stat().st_size):
        raise ValueError("Wrong side, fit, or checkpoint")
    core = large.q.Factor(q.PARENT,b.N[side])
    net = load(path/"final.pt",q.Recovery(k,core,b.N[side])).eval().requires_grad_(False)
    if any(meta[t]!=v for t,v in size(net).items()):
        raise ValueError("Inconsistent deployment size")
    return net


def gather(item,ix,pack,guided):
    d = item["data"]
    data = tuple(d[t][ix].cuda() for t in ("y","observation","tc","anchor","final"))
    clean = d["y"][3600+pack].cuda()
    scores = item["clean"][pack].cuda() if guided else None
    anchor = d["teacher_scores"][ix].cuda() if guided else None
    return data,clean,scores,anchor


def verify_source(side,item,net,ref,transform):
    ids = torch.arange(6)
    d,clean,scores,_ = gather(item,ids,ids//6,True)
    if not torch.equal(clean[:1].expand_as(clean),clean):
        raise ValueError("Broken physical pairing")
    with torch.no_grad():
        actual = q.parts(net.backbone,d[0])
        for src,fresh in zip(d,actual,strict=True):
            torch.testing.assert_close(src,fresh,rtol=.002,atol=.002)
        torch.testing.assert_close(b.forward(ref,transform(clean),side)[0],scores,rtol=.002,atol=.002)
        torch.testing.assert_close(net(d[0]),net.backbone(d[0]))
        torch.testing.assert_close(net(d[0])[:1],net(d[0][:1]),atol=.001,rtol=.001)


@torch.no_grad()
def held(side,net,reader,exact,additional=()):
    ids = b.held_ids(side)
    if len(ids)!=300 or len(np.unique(ids))!=300:
        raise ValueError("Wrong U diagnostic population")
    x = b.tensor(b.roles(side,"U_s")[0][ids])
    x = x/q.rms(x)
    report = {}
    for v in b.VIEWS:
        obs = x if v=="clean" else b.tensor(np.load(b.source_parent(side)/"R0"/(v+".npy"),
                            mmap_mode="r",allow_pickle=False)[:,0])
        if obs.shape!=x.shape:
            raise ValueError("Incomplete held source draws")
        rows = []
        aux = []
        for y,clean in zip(obs.split(24),x.split(24),strict=True):
            target = decide(reader,exact(clean),side)
            data = q.parts(net.backbone,y)
            z = data[-1]
            out = net.recover(data)
            if additional:
                matches = []
                for _,model,encode,_ in additional:
                    label = decide(model,encode(clean),side)
                    matches.extend((decide(model,encode(z),side)==label,decide(model,encode(out),side)==label))
                aux.append(torch.stack(matches,1))
            def counts(w):
                p = decide(reader,exact(w),side)
                u = q.align(w/q.rms(w),clean) if STUDY=="CGR" else q.match(w/q.rms(w),clean,z)
                return (p==target).float(),(u-clean).abs().square().mean(1)
            a,c = counts(z)
            g,d = counts(out)
            if PAIRED_READOUT:
                raw = decide(reader,exact(y),side)==target
                rows.append(torch.stack((a,g,c,d,(a==0)&(g==1),(a==1)&~raw&(g==0),
                                         (a==1)&raw&(g==0)),1))
            else:
                rows.append(torch.stack((a,g,c,d),1))
        values = torch.cat(rows)
        if not values.isfinite().all():
            raise FloatingPointError("Bad held source diagnosis")
        report[v] = dict(n=len(x),parent_agree=int(values[:,0].sum()),new_agree=int(values[:,1].sum()),
                         parent_error=float(values[:,2].mean()),new_error=float(values[:,3].mean()))
        if PAIRED_READOUT:
            report[v]["gain_lossRepair_lossJoint"] = values[:,4:].sum(0).int().tolist()
        if additional:
            counts = torch.cat(aux).sum(0).reshape(-1,2).tolist()
            report[v]["additional"] = {str(t[0]):val for t,val in zip(additional,counts,strict=True)}
        print("HELD",v,report[v],flush=True)
    return report


def fit(side,g,smoke=False):
    start = time.monotonic()
    keys = q.group_keys(g)
    ids = direct.physical(side)
    parent = dev.backbone(side,q.PARENT)
    torch.manual_seed(SEED)
    rng = torch.Generator().manual_seed(SEED)
    net = q.Recovery(keys[-1],parent,b.N[side]).cuda()
    net.backbone.eval().requires_grad_(False)
    if STUDY=="MGD":
        original = readers(side)
        _,ref,exact,transform = original[0]
        checks = []
        for _,model,_,_ in original:
            guard = FrozenStudy("FG04")
            guard.begin_reader(model)
            checks.append((guard,model))
        def closure(model,encode):
            return lambda t:b.forward(model,encode(t),side)
        reader = [closure(model,encode) for _,model,_,encode in original[:2]]
    else:
        ref,exact,transform,guard = direct.bank.first.frozen_reader(side)
        checks = [(guard,ref)]
        def reader(t):
            return b.forward(ref,transform(t),side)
    opt = torch.optim.AdamW(net.field.parameters(),lr=.00035,weight_decay=.001,fused=True)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.00001)
    history,steps = [],0
    for epoch in range(4):
        total = torch.zeros(len(q.FIELDS),device="cuda")
        for j in torch.randperm(16,generator=rng).tolist():
            item = bank.source(side,j,ids)
            if smoke:
                verify_source(side,item,net,ref,transform)
            for ix,pack in direct.bank.bank.batches(rng):
                if STUDY=="XCH":
                    ix = q.shift_pairs(ix,pack,epoch,j)
                data = gather(item,ix,pack,net.guided)
                opt.zero_grad(set_to_none=True)
                loss,record = q.objective(net,*data,reader,1. if smoke else (steps+1)/STEPS)
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(net.field.parameters(),1.,error_if_nonfinite=True)
                if not record.isfinite().all() or (smoke and norm<=0):
                    raise FloatingPointError("Invalid cycle fit")
                opt.step()
                schedule.step()
                total += torch.cat((record,norm.view(1)))
                steps += 1
                if steps in (1,10) or steps%150==0:
                    print("FIT",side,g,steps,float(loss.detach()),round(time.monotonic()-start,2),flush=True)
                if smoke:
                    if PAIRED_READOUT:
                        with torch.no_grad():
                            net.eval()
                            alt = q.Recovery(keys[0],parent,b.N[side]).cuda().eval()
                            alt.load_state_dict(net.state_dict(),strict=True)
                            test = data[0][0][:4]
                            result = q.grouped({net.key:net,alt.key:alt},test)
                            for candidate in (net,alt):
                                torch.testing.assert_close(candidate(test[:1]),result[candidate.key][:1],
                                                           rtol=.001,atol=.001)
                                decide(ref,exact(result[candidate.key]),side)
                    for check,model in checks:
                        check.end_reader(model)
                    if any(p.grad is not None for p in net.backbone.parameters()):
                        raise ValueError("Backbone updated")
                    print("REAL_CHECKPOINT_NO_QUERY_PASS",side,g,flush=True)
                    return
            del item
        history.append((total/1200).tolist())
    if steps!=STEPS or any(p.grad is not None for p in net.backbone.parameters()):
        raise ValueError("Unexpected budget or backbone gradient")
    elapsed = time.monotonic()-start
    net.eval().requires_grad_(False)
    if PAIRED_READOUT:
        alt = q.Recovery(keys[0],parent,b.N[side]).cuda().eval().requires_grad_(False)
        alt.load_state_dict(net.state_dict(),strict=True)
        additional = original[1:] if STUDY=="MGD" else ()
        diagnostics = {m.key:held(side,m,ref,exact,additional) for m in (net,alt)}
    else:
        diagnostics = held(side,net,ref,exact)
    for check,model in checks:
        check.end_reader(model)
    net.cpu()
    for k in keys:
        d = ROOT/side/k
        d.mkdir()
        export(d/"final.pt",net)
        b.save(d/"frozen.json",dict(**signature(side,k),**size(net),fit_seconds=elapsed,
               file_bytes=(d/"final.pt").stat().st_size,peak_MiB=torch.cuda.max_memory_reserved()//2**20,
               history=history,names=list(q.FIELDS),trainable=sum(p.numel() for p in net.field.parameters()),
               source_diagnostic_key=k if PAIRED_READOUT else keys[-1]))
        b.save(d/"held.json",diagnostics[k] if PAIRED_READOUT else diagnostics)
        print("FROZEN",side,k,flush=True)


def tasks():
    jobs = []
    for s in ("lora","wisig"):
        def add(stage,k,deps,outputs):
            jobs.append((s+"-"+stage+"-"+k,stage,[stage,s,k],[s+"-"+d for d in deps],
                         [ROOT/s/file for file in outputs]))
        add("prepare","source",[],["source.json"])
        for g in (1,0):
            tag = "G"+str(g)
            keys = q.group_keys(g)
            add("fit",tag,["prepare-source"],[k+"/frozen.json" for k in keys])
            if PAIRED_READOUT:
                deps = []
                for i in range(len(b.VIEWS)):
                    label = f"{tag}part{i}"
                    outputs = [k+f"/part{i}.npz" for k in keys]
                    if not i:
                        outputs.extend([k+"/cost.json" for k in keys])
                    add("predict",label,["fit-"+tag],outputs)
                    deps.append("predict-"+label)
                add("score","join"+tag,deps,[k+"/complete.json" for k in keys])
                for k in keys:
                    add("score",k,["score-join"+tag],[k+"/paired.json"])
                continue
            add("predict",tag,["fit-"+tag],[k+"/complete.json" for k in keys])
            for k in keys:
                add("score",k,["predict-"+tag],[k+"/paired.json"])
    return sorted(jobs,key=lambda t:0 if t[2][-1]=="G1" else 1)


def required(stage,side):
    if PAIRED_READOUT:
        if stage=="prepare":
            return 8000 if side=="lora" else 4600
        if stage=="predict":
            return 3900 if side=="lora" else 2700
        peak = b.read(ROOT/side/"source.json")["reserved_MiB"]
        return max(5900 if side=="lora" else 3300,int(1.25*peak)+1600)
    if stage=="predict":
        return 6400 if side=="lora" else 4400
    return 7100 if side=="lora" else 3900


if __name__=="__main__":
    if len(sys.argv)==1:
        if PAIRED_READOUT:
            from rec_dispatch import dispatch as launch
            launch(ROOT,tasks(),2*len(q.KEYS),"cycle_field_run.py",required)
        else:
            dispatch(ROOT,tasks(),2*len(q.KEYS),"cycle_field_run.py","cycle_field_run.py",set,dev.Capacity(required))
    else:
        policy()
        mode,side,key = sys.argv[1:]
        if PAIRED_READOUT and [mode,side,key] not in [job[2] for job in tasks()]:
            raise ValueError("Wrong peer task")
        if side not in b.SIDES:
            raise ValueError("Wrong side")
        if PAIRED_READOUT and mode=="score" and key.startswith("join"):
            group = int(key[-1])
            for k in q.group_keys(group):
                probe_views.merge_one(ROOT/side/k,side,k,group)
        elif mode=="score":
            dev.score_one(side,key,folder=ROOT,keys=q.KEYS)
        else:
            if side=="wisig":
                import rx_run
                rx_run.bind()
            if mode=="prepare":
                for g in (1,0):
                    fit(side,g,smoke=True)
                b.save(ROOT/side/"source.json",dict(side=side,parent=q.PARENT,target_reads=0,
                       U_label_reads=0,reserved_MiB=torch.cuda.max_memory_reserved()//2**20))
            elif mode=="fit":
                fit(side,int(key[1:]))
            elif mode=="predict":
                if PAIRED_READOUT:
                    probe_views.predict(ROOT,side,int(key[-1]),q,restore,q.group_keys(int(key[1])))
                else:
                    direct.predict(side,int(key[1:]),root=ROOT,recipe=q,loader=restore)
            else:
                raise ValueError("Wrong task")
