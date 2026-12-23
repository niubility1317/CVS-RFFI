"""Five source receiver fits on the frozen paired bank and an exact held-U diagnostic."""
import sys
import time
import numpy as np
import torch
import fold_mask as q
import band_repair_run as dev
import btl1_residual_run as bank
from band_repair_run import b, policy, export, load, size, direct, dispatch, large
from predict import decide
from risk_field_run import load_order

ROOT = b.RUNS/"20261224-phase1-iq-foldmask-wisig-lora-m4-r01"


def signature(side,k):
    if side not in b.SIDES or k not in q.KEYS:
        raise ValueError("Unknown source fit")
    return dict(side=side,key=k,recipe=[q.CONFIG[k]],parent_key=q.PARENT,
                parent=str(large.ROOT/side/q.PARENT/"final.pt"),seed=2026122201,
                packets=4800,source_observations=62400,noise_pairs=28800,
                target_reads=0,U_label_reads=0,f_updated=False,new_steps=0,
                folds=5,per_fold_packets=3840,per_fold_rows=49920)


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


def compute(side,item,ref,transform):
    d = item["data"]
    def reader(z):
        return b.forward(ref,transform(z),side)[0]
    step = 24 if side=="lora" else 128
    rows = []
    for start,end in ((0,3600),(3600,3900)):
        for ix in torch.arange(start,end).split(step):
            y,z = [d[k][ix].cuda() for k in ("y","final")]
            clean = item["clean"][ix-3600 if start else (ix%1800)//6].cuda()
            rows.append(q.measure(q.describe(y,z),clean,reader,plain=bool(start)))
    return torch.cat(rows)


@torch.no_grad()
def held(side,net,ref,exact,labels):
    ids = b.held_ids(side)
    waves,groups,_ = b.roles(side,"U_s")
    rx = np.searchsorted(labels,groups[ids])
    if (len(np.unique(ids))!=300 or not np.array_equal(np.bincount(rx),np.full(5,60))
            or not np.array_equal(labels[rx],groups[ids])):
        raise ValueError("Bad receiver or held source mapping")
    x = b.tensor(waves[ids])
    x = x/q.rms(x)
    report = {k:{} for k in q.KEYS}
    index = torch.tensor(rx.tolist(),device=x.device)
    for view in b.VIEWS:
        y = x if view=="clean" else b.tensor(np.load(b.source_parent(side)/"R0"/(view+".npy"),
                                      mmap_mode="r",allow_pickle=False)[:,0])
        if y.shape!=x.shape:
            raise ValueError("Incomplete held draws")
        parts = {k:[] for k in q.KEYS}
        for a,c,j in zip(y.split(24),x.split(24),index.split(24),strict=True):
            target = decide(ref,exact(c),side)
            def agree(t):
                return decide(ref,exact(t),side)==target
            z = net.backbone(a)
            data = q.describe(a,z)
            votes = net.votes(data[-1])
            omitted = votes[torch.arange(len(j),device=x.device),j]
            before,loo = agree(z),agree(q.apply_mask(data,omitted))
            for k in q.KEYS:
                result = q.apply_mask(data,q.combine(votes,q.CONFIG[k]))
                hit = agree(result)
                step = (q.rms(result-z)/q.rms(z)).flatten()
                parts[k].append(torch.stack((before,loo,hit,hit&~before,before&~hit,step),1))
        for k in q.KEYS:
            all_rows = torch.cat(parts[k])
            if not all_rows.isfinite().all():
                raise ValueError("Invalid held results")
            def summarize(t):
                return dict(n=len(t),parent_agree=int(t[:,0].sum()),omitted_agree=int(t[:,1].sum()),
                            new_agree=int(t[:,2].sum()),gain=int(t[:,3].sum()),harm=int(t[:,4].sum()),
                            step_rms=float(t[:,5].mean()))
            report[k][view] = dict(**summarize(all_rows),
                   by_receiver=[dict(rx=int(labels[r]),**summarize(all_rows[index==r])) for r in range(5)])
            print("HELD",k,view,report[k][view]["new_agree"],flush=True)
    return report


def fit(side,smoke=False):
    start = time.monotonic()
    ids = direct.physical(side)
    src = b.source_parent(side)
    mates = np.load(src/"mate.npy",allow_pickle=False)
    groups = load_order(side,src,mates,b.ROLES[side][0])[0]
    labels,order = np.unique(groups,return_inverse=True)
    if len(labels)!=q.FOLDS:
        raise ValueError("Unexpected source receivers")
    order = torch.tensor(order.tolist(),dtype=torch.long)
    parent = dev.backbone(side,q.PARENT).cuda().eval().requires_grad_(False)
    ref,exact,transform,guard = direct.bank.first.frozen_reader(side)
    net = q.Recovery(q.KEYS[1],parent,b.N[side]).cuda().eval()
    grams = []
    for j in range(1 if smoke else 16):
        item = bank.source(side,j,ids)
        if smoke:
            with torch.no_grad():
                sample = item["data"]["y"][:4].cuda()
                torch.testing.assert_close(net(sample),item["data"]["final"][:4].cuda(),atol=.002,rtol=.002)
                clean = item["data"]["y"][3600:3604].cuda()
                torch.testing.assert_close(b.forward(ref,transform(clean),side)[0],
                                           item["clean"][:4].cuda(),atol=.002,rtol=.002)
        rows = compute(side,item,ref,transform)
        grams.append(q.moments(rows,order[item["ids"]].cuda()))
        print("SOURCE",side,j+1,len(rows),flush=True)
        del item
    net.coeff.copy_(q.solve(torch.stack(grams).sum(0),3900*len(grams)))
    if smoke:
        with torch.no_grad():
            z = net(sample)
            torch.testing.assert_close(z[:1],net(sample[:1]),rtol=.001,atol=.001)
            if not torch.isfinite(z).all() or not net.coeff.abs().max()>0:
                raise ValueError("Invalid fold fit")
        guard.end_reader(ref)
        b.save(ROOT/side/"source.json",dict(side=side,parent=q.PARENT,target_reads=0,
               U_label_reads=0,reserved_MiB=torch.cuda.max_memory_reserved()//2**20))
        print("REAL_CHECKPOINT_NO_QUERY_PASS",side,flush=True)
        return
    elapsed = time.monotonic()-start
    diag = held(side,net,ref,exact,labels)
    guard.end_reader(ref)
    net.cpu()
    for k in q.KEYS:
        d = ROOT/side/k
        d.mkdir()
        export(d/"final.pt",net)
        b.save(d/"frozen.json",dict(**signature(side,k),**size(net),fit_seconds=elapsed,
               file_bytes=(d/"final.pt").stat().st_size,peak_MiB=torch.cuda.max_memory_reserved()//2**20,
               fitted_values=net.coeff.numel(),omitted_rx=labels.tolist()))
        b.save(d/"held.json",diag[k])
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
        dispatch(ROOT,tasks(),2*len(q.KEYS),"fold_mask_run.py","fold_mask_run.py",set,dev.Capacity(required))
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
