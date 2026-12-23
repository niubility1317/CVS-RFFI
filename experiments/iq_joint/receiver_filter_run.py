"""Paired receiver correction with and without synthetic frontend variation."""
import sys
import time
import numpy as np
import torch
import receiver_filter as q
import band_repair_run as dev
import btl1_residual_run as bank
from band_repair_run import b, policy, export, load, size, direct, dispatch, large
from predict import decide
from cycle_field_run import gather

ROOT = b.RUNS/"20261224-phase1-iq-rxfilter-wisig-lora-m4-r01"
SEED,STEPS = 2026122406,4800


def signature(side,k):
    if side not in b.SIDES or k not in q.KEYS:
        raise ValueError("Invalid filter")
    return dict(side=side,key=k,recipe=[q.CONFIG[k]],parent_key=q.PARENT,
                parent=str(large.ROOT/side/q.PARENT/"final.pt"),seed=SEED,
                packets=4800,source_observations=62400,noise_pairs=28800,
                target_reads=0,U_label_reads=0,f_updated=False,steps=STEPS,new_steps=STEPS)


def restore(side,k):
    path = ROOT/side/k
    meta = b.read(path/"frozen.json")
    if (any(meta.get(t)!=v for t,v in signature(side,k).items())
            or meta["file_bytes"]!=(path/"final.pt").stat().st_size):
        raise ValueError("Wrong side, fit, or checkpoint")
    core = large.q.Factor(q.PARENT,b.N[side])
    net = load(path/"final.pt",q.Recovery(k,core,b.N[side])).eval().requires_grad_(False)
    if any(meta[t]!=v for t,v in size(net).items()):
        raise ValueError("Inconsistent deployment state")
    return net


@torch.no_grad()
def held(side,nets,ref,exact):
    ids = b.held_ids(side)
    if len(ids)!=300 or len(np.unique(ids))!=300:
        raise ValueError("Invalid U diagnostic set")
    x = b.tensor(b.roles(side,"U_s")[0][ids])
    x = x/q.rms(x)
    core = nets[0].backbone
    rng = torch.Generator(device="cuda").manual_seed(SEED+2)
    reports = {net.key:{} for net in nets}
    for v in b.VIEWS:
        y = x if v=="clean" else b.tensor(np.load(b.source_parent(side)/"R0"/(v+".npy"),
                            mmap_mode="r",allow_pickle=False)[:,0])
        if y.shape!=x.shape:
            raise ValueError("Wrong held reference")
        rows = {net.key:[] for net in nets}
        for raw,clean in zip(y.split(24),x.split(24),strict=True):
            z = core(raw)
            label = decide(ref,exact(clean),side)
            def hit(t):
                return decide(ref,exact(t),side)==label
            u = hit(raw)
            a = hit(z)
            # Generate the diagnostic shift independently of the fit.
            ix = torch.arange(52,device=x.device)%len(raw)
            r,g = q.perturb(raw[ix],z[ix],rng)
            r,g = r[:len(raw)],g[:len(raw)]
            h = hit(g)
            for net in nets:
                current = net.field(raw,z)
                c = hit(current)
                t = hit(net.field(r,g))
                error = (q.match(current/q.rms(current),clean,z)-clean).abs().square().mean(1)
                rows[net.key].append(torch.stack((u,a,c,~a&c,a&~c,u&~a,u&~a&c,h,t,error),1))
        for k,items in rows.items():
            data = torch.cat(items)
            if len(data)!=300 or not data.isfinite().all():
                raise ValueError("Bad held measurements")
            report = dict(zip(("raw_agree","parent_agree","new_agree","gain","harm","raw_only",
                         "raw_retained","shift_parent","shift_new"),map(int,data[:,:9].sum(0)),strict=True))
            reports[k][v] = dict(n=300,new_error=float(data[:,9].mean()),**report)
            print("HELD",k,v,report,flush=True)
    return reports


def fit(side,smoke=False):
    start = time.monotonic()
    ids = direct.physical(side)
    parent = dev.backbone(side,q.PARENT).cuda().eval().requires_grad_(False)
    ref,exact,transform,guard = direct.bank.first.frozen_reader(side)
    def reader(t):
        return b.forward(ref,transform(t),side)[0]
    nets,opts,schedules = [],[],[]
    for k in q.KEYS:
        torch.manual_seed(SEED)
        net = q.Recovery(k,parent,b.N[side]).cuda()
        opt = torch.optim.AdamW(net.field.parameters(),lr=.00035,weight_decay=.001,fused=True)
        nets.append(net)
        opts.append(opt)
        schedules.append(torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.00001))
    rng = torch.Generator().manual_seed(SEED)
    aug = torch.Generator(device="cuda").manual_seed(SEED+1)
    histories,steps = [[],[]],0
    for epoch in range(4):
        total = torch.zeros(len(nets),len(q.FIELDS),device="cuda")
        for j in torch.randperm(16,generator=rng).tolist():
            item = bank.source(side,j,ids)
            if smoke:
                ix = torch.arange(6)
                d,clean,scores,_ = gather(item,ix,ix//6,True)
                with torch.no_grad():
                    torch.testing.assert_close(parent(d[0]),d[-1],atol=.002,rtol=.002)
                    torch.testing.assert_close(reader(clean),scores,atol=.002,rtol=.002)
            for ix,pack in direct.bank.bank.batches(rng):
                source = item["data"]
                y,z,old = [source[t][ix].cuda() for t in ("y","final","teacher_scores")]
                x,teacher = source["y"][3600+pack].cuda(),item["clean"][pack].cuda()
                for i,net in enumerate(nets):
                    opts[i].zero_grad(set_to_none=True)
                    loss,record = q.objective(net,y,z,x,teacher,old,reader,aug)
                    loss.backward()
                    norm = torch.nn.utils.clip_grad_norm_(net.field.parameters(),1.,error_if_nonfinite=True)
                    if not record.isfinite().all() or (smoke and norm<=0):
                        raise FloatingPointError("Invalid filter update")
                    opts[i].step()
                    schedules[i].step()
                    total[i] += torch.cat((record,norm.view(1)))
                steps += 1
                if steps in (1,10) or steps%150==0:
                    print("FIT",side,steps,(total[:,0]/((steps-1)%1200+1)).tolist(),
                          round(time.monotonic()-start,2),flush=True)
                if smoke:
                    with torch.no_grad():
                        waves = q.grouped({m.key:m for m in nets},y[:4])
                        for m in nets:
                            torch.testing.assert_close(waves[m.key][:1],m(y[:1]),rtol=.001,atol=.001)
                        if any(p.grad is not None for mod in (ref,parent) for p in mod.parameters()):
                            raise ValueError("Unfrozen teacher")
                    guard.end_reader(ref)
                    b.save(ROOT/side/"source.json",dict(side=side,parent=q.PARENT,target_reads=0,
                           U_label_reads=0,reserved_MiB=torch.cuda.max_memory_reserved()//2**20))
                    print("REAL_CHECKPOINT_NO_QUERY_PASS",side,flush=True)
                    return
            del item
        for h,v in zip(histories,total,strict=True):
            h.append((v/1200).tolist())
    if steps!=STEPS:
        raise ValueError("Wrong step count")
    elapsed = time.monotonic()-start
    for net in nets:
        net.eval().requires_grad_(False)
    diagnostics = held(side,nets,ref,exact)
    guard.end_reader(ref)
    for net,h in zip(nets,histories,strict=True):
        k = net.key
        d = ROOT/side/k
        d.mkdir()
        net.cpu()
        export(d/"final.pt",net)
        b.save(d/"frozen.json",dict(**signature(side,k),**size(net),joint_fit_seconds=elapsed,
               file_bytes=(d/"final.pt").stat().st_size,peak_MiB=torch.cuda.max_memory_reserved()//2**20,
               history=h,names=list(q.FIELDS),trainable=sum(p.numel() for p in net.field.parameters()),
               source_diagnostic_key=k))
        b.save(d/"held.json",diagnostics[k])
        print("FROZEN",side,k,flush=True)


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
        dispatch(ROOT,tasks(),2*len(q.KEYS),"receiver_filter_run.py","receiver_filter_run.py",set,dev.Capacity(required))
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
                direct.predict(side,0,root=ROOT,recipe=q,loader=restore)
            else:
                raise ValueError("Wrong task")
