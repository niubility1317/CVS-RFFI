"""Group robustness on source U slopes, then the fixed development panel."""
import sys
import time
import torch
import os
import frame_guard_run as bank
from frame_guard_run import b,dev,direct,large,export,load,policy,size,decide

STUDY = os.environ.get("REC_MARGIN_STUDY","GMR")
if STUDY=="GMR":
    import group_margin as q
    ROOT = b.RUNS/"20261226-phase1-iq-groupmargin-wisig-lora-m6-r01"
elif STUDY=="SJR":
    import repeat_margin as q
    ROOT = b.RUNS/"20261226-phase1-iq-repeatmargin-wisig-lora-m6-r01"
else:
    raise ValueError("Unknown margin study")


def signature(side,k):
    if side not in b.SIDES or k not in q.KEYS:
        raise ValueError("Unexpected side or estimator")
    return dict(side=side,key=k,recipe=q.CONFIG[k],parent_key=q.PARENT,
                parent=str(large.ROOT/side/q.PARENT/"final.pt"),seed=2026122201,
                packets=4800,source_observations=62400,noise_pairs=28800,
                folds=5,per_fold_packets=3840,per_fold_rows=49920,cached_stages=str(bank.bank.ROOT/side),
                target_reads=0,U_label_reads=0,f_updated=False,new_steps=0)


def restore(side,k):
    d = ROOT/side/k
    meta = b.read(d/"frozen.json")
    if (any(meta.get(t)!=v for t,v in signature(side,k).items())
            or meta["file_bytes"]!=(d/"final.pt").stat().st_size):
        raise ValueError("Mismatched source model")
    net = q.Recovery(k,large.q.Factor(q.PARENT,b.N[side]),b.N[side])
    load(d/"final.pt",net).eval().requires_grad_(False)
    if size(net)["parameters"]!=8879972 or any(meta[a]!=v for a,v in size(net).items()):
        raise ValueError("Mismatched payload")
    return net


def calibrate(side,models,ids,groups,smoke,ref,transform):
    _,assignment = groups.unique(sorted=True,return_inverse=True)
    def reader(z):
        return b.forward(ref,transform(z),side)[0]
    total,counts = None,None
    for j in range(1 if smoke else 16):
        item = bank.bank.source(side,j,ids)
        d = item["data"]
        if smoke:
            with torch.no_grad():
                sample = d["y"][:8].cuda()
                net = next(iter(models.values()))
                torch.testing.assert_close(net.backbone(sample),d["final"][:8].cuda(),atol=.002,rtol=.002)
                torch.testing.assert_close(reader(d["y"][3600:3608].cuda()),
                                           item["clean"][:8].cuda(),atol=.003,rtol=.003)
        rows = []
        clean = item["clean"].cuda()
        if STUDY=="SJR":
            peer = q.competitor(d["teacher_scores"].cuda(),clean)
        for start,end in ((0,3600),(3600,3900)):
            for ix in torch.arange(start,end).split(24 if side=="lora" else 128):
                index = ix-3600 if start else (ix%1800)//6
                data = q.describe(d["y"][ix].cuda(),d["final"][ix].cuda())
                if STUDY=="SJR":
                    rows.append(q.slopes(data,clean[index],reader,peer[ix],bool(start)))
                else:
                    rows.append(q.slope(data,clean[index],reader,plain=bool(start)))
        g,n = q.moments(torch.cat(rows),assignment[item["ids"]].cuda(),clean)
        if total is None:
            total,counts = g,n
        else:
            total += g
            counts += n
        print("FIT",side,j+1,int(counts.sum()),flush=True)
    if int(counts.sum())!=(3900 if smoke else 62400):
        raise ValueError("Invalid fitted population")
    summaries = {}
    for key,m in models.items():
        answer,evidence = q.solve(total,counts,key)
        m.coeff.copy_(answer)
        summaries[key] = dict(counts=counts.tolist(),history=evidence.tolist())
    if smoke:
        outputs = q.grouped(models,sample)
        for key,m in models.items():
            with torch.no_grad():
                torch.testing.assert_close(outputs[key][:1],m(sample[:1]),atol=.001,rtol=.001)
                if not m.coeff.abs().max()>0:
                    raise ValueError("Inactive robust solution")
    return summaries


@torch.no_grad()
def held(side,models,ref,exact,groups):
    ids = b.held_ids(side)
    iq,receivers,_ = b.roles(side,"U_s")
    labels = groups.unique(sorted=True)
    index = torch.tensor(receivers[ids].tolist(),dtype=torch.long)
    rx = torch.searchsorted(labels,index)
    if (len(ids)!=300 or not torch.equal(labels[rx],index) or
            not torch.equal(rx.bincount(),torch.full((5,),60))):
        raise ValueError("Wrong independent U receiver groups")
    import numpy as np
    x = b.tensor(iq[ids])
    x = x/q.base.rms(x)
    parent = next(iter(models.values())).backbone
    result = {k:{} for k in models}
    for scene in b.VIEWS:
        y = x if scene=="clean" else b.tensor(np.load(b.source_parent(side)/"R0"/(scene+".npy"),
                                            mmap_mode="r",allow_pickle=False)[:,0])
        traces = {k:[] for k in models}
        for a,c,j in zip(y.split(24),x.split(24),rx.split(24),strict=True):
            z = parent(a)
            data = q.describe(a,z)
            target = decide(ref,exact(c),side)
            def hit(v):
                return decide(ref,exact(v),side)==target
            old,raw = hit(z),hit(a)
            for k,m in models.items():
                change = q.edits(data,m.coeff)
                omitted = hit(q.render(z,change[torch.arange(len(j),device=z.device),j.to(z.device)]))
                out = q.render(z,change.mean(1))
                new = hit(out)
                traces[k].append(torch.stack((~old & new,old & ~raw & ~new,old & raw & ~new,
                    bank.q.wave_error(z,c),bank.q.wave_error(out,c),
                    (q.base.rms(out-z)/q.base.rms(z)).flatten(),old,new,omitted),1).cpu())
        for k in models:
            t = torch.cat(traces[k])
            if not t.isfinite().all():
                raise ValueError("Nonfinite diagnostic")
            result[k][scene] = dict(n=len(t),gain_lossRepair_lossJoint=t[:,:3].sum(0).tolist(),
                   wave_before_after_step=t[:,3:6].mean(0).tolist(),base_new_omitted=t[:,6:].sum(0).tolist(),
                   by_rx={str(int(r)):t[rx==i,6:].sum(0).tolist() for i,r in enumerate(labels)})
        print("HELD",side,scene,flush=True)
    return result


def fit(side,smoke):
    start = time.monotonic()
    ids,groups = bank.assignment(side)
    parent = dev.backbone(side,q.PARENT).cuda().eval().requires_grad_(False)
    models = {k:q.Recovery(k,parent,b.N[side]).cuda().eval() for k in q.KEYS}
    ref,exact,transform,guard = direct.bank.first.frozen_reader(side)
    info = calibrate(side,models,ids,groups,smoke,ref,transform)
    if smoke:
        guard.end_reader(ref)
        b.save(ROOT/side/"source.json",dict(side=side,target_reads=0,U_label_reads=0,
               reserved_MiB=torch.cuda.max_memory_reserved()//2**20))
        print("REAL_CHECKPOINT_NO_QUERY_PASS",side,flush=True)
        return
    elapsed = time.monotonic()-start
    diagnostic = held(side,models,ref,exact,groups)
    guard.end_reader(ref)
    for k,m in models.items():
        d = ROOT/side/k
        d.mkdir()
        export(d/"final.pt",m.cpu())
        b.save(d/"held.json",diagnostic[k])
        b.save(d/"frozen.json",dict(**signature(side,k),**size(m),fit_seconds=elapsed,
               diagnostic_seconds=time.monotonic()-start-elapsed,source_moments=info[k],
               file_bytes=(d/"final.pt").stat().st_size,peak_MiB=torch.cuda.max_memory_reserved()//2**20))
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
        return 7800 if side=="lora" else 5500
    return 9300 if side=="lora" else 5900


if __name__=="__main__":
    if len(sys.argv)==1:
        from rec_dispatch import dispatch
        dispatch(ROOT,tasks(),2*len(q.KEYS),"group_margin_run.py",required)
    else:
        policy()
        mode,side,key = sys.argv[1:]
        if [mode,side,key] not in [job[2] for job in tasks()]:
            raise ValueError("Unknown source fit or score")
        if mode=="score":
            dev.score_one(side,key,folder=ROOT,keys=q.KEYS)
        else:
            if side=="wisig":
                import rx_run
                rx_run.bind()
            if mode in ("prepare","fit"):
                fit(side,mode=="prepare")
            else:
                direct.predict(side,0,root=ROOT,recipe=q,loader=restore)
