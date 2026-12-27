"""Fit from clean U and paired BTL1 draws, then use the original seven-view scorer."""
import sys
import os
import time
import torch
import frame_guard_run as bank
from frame_guard_run import b,dev,direct,large,export,load,policy,size,decide

STUDY = os.environ.get("REC_COV_STUDY","WNR")
if STUDY=="WNR":
    import covariance_iq as q
    ROOT = b.RUNS/"20261226-phase1-iq-covariance-wisig-lora-m8-r01"
elif STUDY=="WCT":
    import carrier_transport as q
    import probe_views
    ROOT = b.RUNS/"20261227-phase1-iq-transport-wisig-lora-m8-r01"
else:
    raise ValueError("Unexpected moment study")


def signature(side,k):
    if side not in b.SIDES or k not in q.KEYS:
        raise ValueError("Unexpected side or estimator")
    return dict(side=side,key=k,recipe=list(q.CONFIG[k]),parent_key=q.PARENT,
                parent=str(large.ROOT/side/q.PARENT/"final.pt"),seed=2026122612,
                packets=3840,source_observations=49920,noise_pairs=23040,
                held_rx=8 if side=="wisig" else 4,cached_stages=str(bank.bank.ROOT/side),
                target_reads=0,U_label_reads=0,f_updated=False,new_steps=0)


def restore(side,k):
    d = ROOT/side/k
    meta = b.read(d/"frozen.json")
    if (any(meta.get(t)!=v for t,v in signature(side,k).items())
            or meta["file_bytes"]!=(d/"final.pt").stat().st_size):
        raise ValueError("Mismatched source model")
    net = q.Recovery(k,large.q.Factor(q.PARENT,b.N[side]),b.N[side])
    load(d/"final.pt",net).eval().requires_grad_(False)
    if size(net)["parameters"]!=(8942100 if STUDY=="WCT" else 8908820) or any(meta[a]!=v for a,v in size(net).items()):
        raise ValueError("Mismatched payload")
    return net


def rows(side,j,ids,groups):
    item = bank.bank.source(side,j,ids)
    train,held = bank.split(item,groups,signature(side,q.KEYS[-1])["held_rx"])
    return item["data"],train,held


@torch.no_grad()
def calibrate(side,models,ids,groups,smoke):
    n = b.N[side]
    clean = []
    shard_ids = range(1 if smoke else 16)
    for j in shard_ids:
        d,index,_ = rows(side,j,ids,groups)
        clean.append(d["y"][3600+index].cuda())
    pilot,mu,basis,signal = q.signal_basis(torch.cat(clean))
    for m in models.values():
        m.pilot.copy_(pilot)
        m.mu.copy_(mu)
        m.basis.copy_(basis)
    count = torch.zeros(4,dtype=torch.long,device="cuda")
    pairs = []
    cov = torch.zeros(4,2,q.RANK,q.RANK,dtype=torch.complex128,device="cuda")
    for j in shard_ids:
        d,train,_ = rows(side,j,ids,groups)
        x = d["y"][3600+train].cuda()
        truth = (q.coordinates(x,pilot)[0]-mu) @ basis
        for a in torch.arange(1440).split(60):
            ix = train[a//6]*6+a%6
            both = torch.cat((ix,ix+1800))
            y,z = d["y"][both].cuda(),d["final"][both].cuda()
            _,_,h,level = m.encode(y,z)
            if STUDY=="WCT":
                pairs.append((h,truth[a//6].repeat(2,1),level))
                count += torch.bincount(level,minlength=4)
                continue
            sizes,gram = q.noise_moments(h,truth[a//6].repeat(2,1),level)
            count += sizes
            cov += gram
        print("FIT",side,j+1,count.tolist(),flush=True)
    if int(count.sum())!=len(shard_ids)*2880:
        raise ValueError("Unmatched noise pairs")
    if STUDY=="WCT":
        weights,counts = q.solve(*(torch.cat(col) for col in zip(*pairs,strict=True)))
        for k,m in models.items():
            m.weight.copy_(weights[k])
        return dict(counts=counts,signal_trace=float(signal.diagonal().real.sum()))
    for k,m in models.items():
        w = q.solve(signal.to(torch.complex128),count,cov,k)
        m.weight.copy_(torch.view_as_real(w))
    return dict(counts=count.tolist(),signal_trace=float(signal.diagonal().real.sum()),
                noise_trace=cov.diagonal(dim1=-2,dim2=-1).real.sum(-1).tolist())


@torch.no_grad()
def check(side,models,ids,groups):
    d,train,_ = rows(side,0,ids,groups)
    sample = d["y"][train[:8]*6].cuda()
    first = models[q.KEYS[0]]
    torch.testing.assert_close(first.backbone(sample),d["final"][train[:8]*6].cuda(),atol=.002,rtol=.002)
    output = q.grouped(models,sample)
    for k,m in models.items():
        torch.testing.assert_close(output[k][:1],m(sample[:1]),atol=.001,rtol=.001)
        if not output[k].isfinite().all() or not m.weight.abs().max()>0:
            raise ValueError("Invalid calibration")


@torch.no_grad()
def held(side,models,ids,groups):
    ref,exact,_,guard = direct.bank.first.frozen_reader(side)
    chunks = {k:[] for k in models}
    first = models[q.KEYS[0]]
    for j in range(16):
        d,_,test = rows(side,j,ids,groups)
        # Six packets per shard, both draws of each impaired scene, and clean.
        ix = test[::10]
        order = ix[:,None]*6+torch.arange(6)
        order = torch.cat((order,order+1800,(ix+3600)[:,None]),1).flatten()
        x = d["y"][3600+ix].cuda()
        target = decide(ref,exact(x),side).repeat_interleave(13)
        for ix0 in torch.arange(len(order)).split(26):
            y = d["y"][order[ix0]].cuda()
            z = d["final"][order[ix0]].cuda()
            x0 = x[ix0//13]
            raw = decide(ref,exact(y),side)==target[ix0]
            hit = decide(ref,exact(z),side)==target[ix0]
            enc = first.encode(y,z)
            for k,m in models.items():
                out = m.synthesize(enc)
                new = decide(ref,exact(out),side)==target[ix0]
                chunks[k].append(torch.stack((~hit & new,hit & ~raw & ~new,hit & raw & ~new,
                     bank.q.wave_error(z,x0),bank.q.wave_error(out,x0),
                     (q.rms(out-z)/q.rms(z)).flatten(),hit,new),1).cpu())
    guard.end_reader(ref)
    def summarize(a):
        if not a.isfinite().all():
            raise ValueError("Nonfinite held result")
        return dict(n=len(a),gain_lossRepair_lossJoint=a[:,:3].sum(0).tolist(),
                    wave_before_after_step=a[:,3:6].mean(0).tolist(),base_new_agree=a[:,6:].sum(0).tolist())
    report = {}
    for k,parts in chunks.items():
        a = torch.cat(parts).view(96,13,8)
        impaired = a[:,:12].reshape(192,6,8)
        report[k] = dict(six=summarize(impaired.flatten(0,1)),
                         views={v:summarize(a[:,12] if not i else impaired[:,i-1]) for i,v in enumerate(b.VIEWS)})
    return report


def fit(side,smoke):
    start = time.monotonic()
    ids,groups = bank.assignment(side)
    parent = dev.backbone(side,q.PARENT).cuda().eval().requires_grad_(False)
    models = {k:q.Recovery(k,parent,b.N[side]).cuda().eval() for k in q.KEYS}
    info = calibrate(side,models,ids,groups,smoke)
    check(side,models,ids,groups)
    if smoke:
        b.save(ROOT/side/"source.json",dict(side=side,target_reads=0,U_label_reads=0,
               reserved_MiB=torch.cuda.max_memory_reserved()//2**20))
        print("REAL_CHECKPOINT_NO_QUERY_PASS",side,flush=True)
        return
    elapsed = time.monotonic()-start
    diagnostic = held(side,models,ids,groups)
    for k,m in models.items():
        d = ROOT/side/k
        d.mkdir()
        export(d/"final.pt",m.cpu())
        b.save(d/"held.json",diagnostic[k])
        b.save(d/"frozen.json",dict(**signature(side,k),**size(m),fit_seconds=elapsed,
               diagnostic_seconds=time.monotonic()-start-elapsed,source_moments=info,
               file_bytes=(d/"final.pt").stat().st_size,peak_MiB=torch.cuda.max_memory_reserved()//2**20))
        print("FROZEN",side,k,flush=True)


def tasks():
    if STUDY=="WCT":
        return probe_views.tasks(ROOT,q.KEYS)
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
    if STUDY=="WCT" and stage in ("fit","predict"):
        peak = b.read(ROOT/side/"source.json")["reserved_MiB"]
        return max(5100 if side=="lora" else 3900,int(peak*1.3)+1800)
    if stage=="predict":
        return 7800 if side=="lora" else 5500
    return 11800 if side=="lora" else 5300


if __name__=="__main__":
    if len(sys.argv)==1:
        from rec_dispatch import dispatch
        dispatch(ROOT,tasks(),2*len(q.KEYS),"covariance_iq_run.py",required)
    else:
        policy()
        mode,side,key = sys.argv[1:]
        if [mode,side,key] not in [job[2] for job in tasks()]:
            raise ValueError("Unknown source fit or score")
        if mode=="score" and key=="join":
            for k in q.KEYS:
                probe_views.merge_one(ROOT/side/k,side,k)
        elif mode=="score":
            dev.score_one(side,key,folder=ROOT,keys=q.KEYS)
        else:
            if side=="wisig":
                import rx_run
                rx_run.bind()
            if mode in ("prepare","fit"):
                fit(side,mode=="prepare")
            elif STUDY=="WCT":
                probe_views.predict(ROOT,side,int(key[4:]),q,restore)
            else:
                direct.predict(side,0,root=ROOT,recipe=q,loader=restore)
