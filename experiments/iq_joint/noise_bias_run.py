"""Source-only two-draw supervision with an independently evaluated noiseless teacher."""
import sys
import time
import numpy as np
import torch
import noise_bias as q
import band_repair_run as dev
import btl1_residual_run as bank
import lcd6_shared_run as library
from band_repair_run import b, policy, export, load, size, direct, dispatch, large
from predict import decide
from cycle_field_run import gather

CACHE = b.RUNS/"20261224-phase1-iq-noisebias-wisig-lora-m4-r01"
ROOT = b.RUNS/"20261224-phase1-iq-noisebias-wisig-lora-m4-r02"
SEED,STEPS = 2026122409,4800


def signature(side,k):
    if side not in b.SIDES or k not in q.KEYS:
        raise ValueError("Unknown mode")
    return dict(side=side,key=k,recipe=[q.CONFIG[k]],parent_key=q.PARENT,
                parent=str(large.ROOT/side/q.PARENT/"final.pt"),seed=SEED,
                packets=4800,source_observations=62400,noise_pairs=28800,pre_noise_refs=28800,
                pre_noise_cache=str(CACHE/side),
                target_reads=0,U_label_reads=0,f_updated=False,steps=STEPS,
                new_steps=STEPS if k==q.KEYS[1] else 0)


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


def matched_source(side,j,ids,item):
    i = j%8
    cache = library.bank.cache(side,i,ids[i])
    signals,first,second = [],[],[]
    for e in (2*(j//8),2*(j//8)+1):
        block = cache[library.bank.schedule(True,e,i)[0]]
        y = library.select_packets(block,i)[0]
        # Select the very same six positions from the signal, before additive
        # noise. The selection function only depends on IDs and the shard.
        ref = dict(block,raw=[(block["s"][None].expand(2,-1,-1),)])
        signal = library.select_packets(ref,i)[0][:900]
        signals.append(signal)
        first.append(y[:900])
        second.append(y[900:1800])
    z = torch.cat(signals)
    if (not torch.equal(torch.cat(first+second),item["data"]["y"][:3600]) or
            z.shape!=(1800,b.N[side]) or not z.isfinite().all()):
        raise ValueError("Different waveform or order in source caches")
    return z


@torch.no_grad()
def teach(side,j,ids,item,parent,reader,smoke):
    s = matched_source(side,j,ids,item)
    if smoke:
        s = s[:24]
    values,scores = [],[]
    for t in s.split(32 if side=="lora" else 128):
        z = parent(t.cuda())
        values.append(z.cpu())
        scores.append(reader(z).cpu())
    return torch.cat(values),torch.cat(scores)


def targets(item,baseline,ix):
    waves,scores = baseline
    if len(ix)!=52 or not torch.equal(ix[:24]+1800,ix[24:48]) or ix[-4:].min()<3600:
        raise ValueError("Mismatched noise pairs")
    def select(x,name):
        return torch.cat((x[ix[:24]].repeat(2,1),item["data"][name][ix[-4:]])).cuda()
    return select(waves,"final"),select(scores,"teacher_scores")


@torch.no_grad()
def held(side,net,ref,exact):
    ids = b.held_ids(side)
    if len(ids)!=300 or len(np.unique(ids))!=300:
        raise ValueError("Wrong held source population")
    clean = b.tensor(b.roles(side,"U_s")[0][ids])
    clean = clean/q.rms(clean)
    reports = {k:{} for k in q.KEYS}
    for view in b.VIEWS:
        if view=="clean":
            y = signal = clean
        else:
            arr = np.load(b.source_parent(side)/"R0"/(view+".npy"),mmap_mode="r",allow_pickle=False)
            y,signal = b.tensor(arr[:,0]),b.tensor(arr[:,1])
        if y.shape!=signal.shape or y.shape!=clean.shape:
            raise ValueError("Bad source references")
        rows = {k:[] for k in q.KEYS}
        for t,s,x in zip(y.split(24),signal.split(24),clean.split(24),strict=True):
            label = decide(ref,exact(x),side)
            data = q.parts(net.backbone,t)
            z = data[-1]
            teacher = net.backbone(s)
            before = decide(ref,exact(z),side)==label
            oracle = decide(ref,exact(teacher),side)==label
            target = q.match(teacher/q.rms(teacher),z/q.rms(z),teacher)
            def error(w):
                return (w/q.rms(w)-target).abs().square().mean(1)
            out = net.estimates(data)
            for k,mode in q.CONFIG.items():
                result = out[mode]
                hit = decide(ref,exact(result),side)==label
                rows[k].append(torch.stack((before,oracle,hit,hit&~before,before&~hit,
                    ~before&oracle,~before&oracle&hit,error(z),error(result)),1))
        for k in q.KEYS:
            a = torch.cat(rows[k])
            if not a.isfinite().all():
                raise FloatingPointError("Bad held diagnostic")
            counts = dict(zip(("parent_agree","teacher_agree","new_agree","gain","harm",
                        "teacher_repairs","retained_repairs"),map(int,a[:,:7].sum(0)),strict=True))
            reports[k][view] = dict(n=300,parent_error=float(a[:,7].mean()),new_error=float(a[:,8].mean()),
                                    **counts)
            print("HELD",k,view,counts,flush=True)
    return reports


def fit(side,smoke=False):
    start = time.monotonic()
    ids = direct.physical(side)
    parent = dev.backbone(side,q.PARENT).cuda().eval().requires_grad_(False)
    ref,exact,transform,guard = direct.bank.first.frozen_reader(side)
    def reader(t):
        return b.forward(ref,transform(t),side)[0]
    torch.manual_seed(SEED)
    net = q.Recovery(q.KEYS[1],parent,b.N[side]).cuda()
    opt = torch.optim.AdamW(net.field.parameters(),lr=.00035,weight_decay=.001,fused=True)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.00001)
    rng = torch.Generator().manual_seed(SEED)
    history,steps = [],0
    for epoch in range(4):
        total = torch.zeros(len(q.FIELDS),device="cuda")
        for j in torch.randperm(16,generator=rng).tolist():
            item = bank.source(side,j,ids)
            path = CACHE/side/("teacher"+str(j)+".pt")
            baseline = torch.load(str(path),map_location="cpu",weights_only=True,mmap=True)
            if baseline[0].shape!=(1800,b.N[side]) or baseline[1].shape!=(1800,b.CLASSES[side]):
                raise ValueError("Wrong pre-noise reference shape")
            if smoke:
                fresh = teach(side,j,ids,item,parent,reader,True)
                for value,stored in zip(fresh,baseline,strict=True):
                    torch.testing.assert_close(value,stored[:24],rtol=.002,atol=.002)
            for ix,pack in direct.bank.bank.batches(rng):
                if smoke:
                    ix = torch.cat((torch.arange(24),torch.arange(1800,1824),torch.arange(3600,3604)))
                    pack = torch.cat((torch.arange(24)//6,torch.arange(24)//6,torch.arange(4)))
                data = gather(item,ix,pack,False)[0]
                y = data[0]
                if smoke:
                    with torch.no_grad():
                        torch.testing.assert_close(parent(y[:4]),data[-1][:4],atol=.002,rtol=.002)
                        torch.testing.assert_close(net(y[:4]),parent(y[:4]))
                goal,soft = targets(item,baseline,ix)
                opt.zero_grad(set_to_none=True)
                loss,record = q.objective(net,data,goal,soft,reader)
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(net.field.parameters(),1.,error_if_nonfinite=True)
                if not record.isfinite().all() or (smoke and norm<=0):
                    raise FloatingPointError("Invalid cross-draw objective")
                opt.step()
                schedule.step()
                steps += 1
                total += torch.cat((record,norm.view(1)))
                if steps in (1,10) or steps%150==0:
                    print("FIT",side,steps,float(loss.detach()),round(time.monotonic()-start,2),flush=True)
                if smoke:
                    guard.end_reader(ref)
                    with torch.no_grad():
                        if any(p.grad is not None for obj in (parent,ref) for p in obj.parameters()):
                            raise ValueError("Unfrozen teacher")
                        torch.testing.assert_close(net(y[:4])[:1],net(y[:1]),rtol=.001,atol=.001)
                    b.save(ROOT/side/"source.json",dict(side=side,parent=q.PARENT,target_reads=0,
                           U_label_reads=0,reserved_MiB=torch.cuda.max_memory_reserved()//2**20))
                    print("REAL_CHECKPOINT_NO_QUERY_PASS",side,flush=True)
                    return
            del item,baseline
        history.append((total/1200).tolist())
    if steps!=STEPS:
        raise ValueError("Wrong fit length")
    elapsed = time.monotonic()-start
    net.eval().requires_grad_(False)
    diagnostics = held(side,net,ref,exact)
    guard.end_reader(ref)
    net.cpu()
    for k in q.KEYS:
        d = ROOT/side/k
        d.mkdir()
        export(d/"final.pt",net)
        b.save(d/"frozen.json",dict(**signature(side,k),**size(net),fit_seconds=elapsed,
                file_bytes=(d/"final.pt").stat().st_size,peak_MiB=torch.cuda.max_memory_reserved()//2**20,
                history=history,names=list(q.FIELDS),trainable=sum(p.numel() for p in net.field.parameters())))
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
        dispatch(ROOT,tasks(),2*len(q.KEYS),"noise_bias_run.py","noise_bias_run.py",set,dev.Capacity(required))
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
