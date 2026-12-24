"""Matched source gradients, RX exclusion and independent frozen-reader diagnostics."""
import sys
import time
import numpy as np
import torch
import reader_transfer as q
import band_repair_run as dev
import btl1_residual_run as bank
from band_repair_run import b, policy, export, load, size, direct, dispatch, large
from cross_equalizer import distance, advance
from frozen_guide_run import FrozenStudy
from predict import decide
from risk_field_run import load_order

ROOT = b.RUNS/"20261224-phase1-iq-reader-transfer-wisig-lora-m8-r01"
SEEDS = (2026092701,2026092702,2026092703)


def order(side):
    if side not in b.SIDES:
        raise ValueError("Unexpected dataset")
    return (1,0,2) if side=="lora" else (0,1,2)


def signature(side,k):
    if k not in q.KEYS:
        raise ValueError("Unknown source fit")
    readers = [SEEDS[i] for i in order(side)]
    return dict(side=side,key=k,recipe=list(q.CONFIG[k]),parent_key=q.PARENT,
                parent=str(large.ROOT/side/q.PARENT/"final.pt"),seed=2026122201,
                packets=4800,source_observations=62400,noise_pairs=28800,
                target_reads=0,U_label_reads=0,f_updated=False,new_steps=0,
                folds=5,per_fold_packets=3840,per_fold_rows=49920,
                guidance=readers[:1+int(q.CONFIG[k][0])],evaluation=readers[0],diagnostic=readers[2])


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


def readers(side):
    if side=="wisig":
        import paper_main
        group = [(seed,net,exact,exact) for seed,net,exact in paper_main.readers(side)]
    else:
        import e112_recovery as er
        cfg = er.bind(b.PROJECT)
        if (er.SAT!="20261213-phase1-lora-pamf18-sat-m3-r02" or er.READER!=SEEDS[1]
                or b.FULL/"source"!=b.PROJECT/cfg["source_root"] or tuple(er.views)!=b.VIEWS):
            raise ValueError("Wrong E112 lineage")
        group = []
        try:
            for seed in SEEDS:
                er.READER = seed
                group.append((seed,*er.teacher(b.PROJECT,cfg)))
        finally:
            er.READER = SEEDS[1]
    if tuple(t[0] for t in group)!=SEEDS:
        raise ValueError("Wrong reader order")
    return [group[i] for i in order(side)]


def compute(side,item,refs,verify=False):
    d = item["data"]
    step = 24 if side=="lora" else 128
    clean,rows = [],[[],[]]
    for seed,model,_,transform in refs:
        scores = torch.cat([b.forward(model,transform(u.cuda()),side)[0]
                            for u in d["y"][3600:].split(step)])
        clean.append(scores)
    if verify:
        torch.testing.assert_close(clean[0],item["clean"].cuda(),atol=.002,rtol=.002)
    for start,end in ((0,3600),(3600,3900)):
        for ix in torch.arange(start,end).split(step):
            data = q.describe(d["y"][ix].cuda(),d["final"][ix].cuda())
            index = ix-3600 if start else (ix%1800)//6
            for j,(_,model,_,transform) in enumerate(refs):
                def reader(t):
                    return b.forward(model,transform(t),side)[0]
                rows[j].append(q.slope(data,clean[j][index],reader,plain=bool(start)))
    return [torch.cat(v) for v in rows]


@torch.no_grad()
def diagnostic(side,models,refs,labels,smoke):
    ids = b.held_ids(side)
    waves,groups,_ = b.roles(side,"U_s")
    rx = np.searchsorted(labels,groups[ids])
    if (len(np.unique(ids))!=300 or not np.array_equal(np.bincount(rx),np.full(5,60))
            or not np.array_equal(labels[rx],groups[ids])):
        raise ValueError("Bad held source mapping")
    x = b.tensor(waves[ids])
    x = x/q.rms(x)
    index = torch.tensor(rx.tolist(),device=x.device)
    rows = []
    parent = models[q.KEYS[0]].backbone
    for v in b.VIEWS:
        if v=="clean":
            y = s = x
        else:
            a = np.load(b.source_parent(side)/"R0"/(v+".npy"),mmap_mode="r",allow_pickle=False)
            y,s = b.tensor(a[:,0]),b.tensor(a[:,1])
        if y.shape!=x.shape or s.shape!=x.shape:
            raise ValueError("Incomplete held observations")
        results = []
        for obs,signal,clean,rcv in zip(y.split(24),s.split(24),x.split(24),index.split(24),strict=True):
            z = parent(obs)
            data = q.describe(obs,z)
            batch = [clean,z]
            keys = ["ground","base"]
            for number in (0,2):
                key = q.KEYS[number]
                changes = q.edits(data,models[key].coeff)
                # Use the same number of source receivers for the two comparisons.
                # The included fold omits the next physical RX in sorted order.
                r = torch.arange(len(obs),device=z.device)
                for tag,step in (("omitted",changes[r,rcv]),("included",changes[r,(rcv+1)%5]),
                                 ("mean",q.combine(changes,False)),("guard",q.combine(changes,True))):
                    keys.append(("dual_" if number else "single_")+tag)
                    batch.append(q.render(z,step))
            flat = torch.cat(batch)
            anchor = advance(signal) if v!="clean" and side=="wisig" else signal
            mse = torch.stack([distance(t,clean,anchor) for t in batch])
            changes = torch.stack([(q.rms(t-z)/q.rms(z)).flatten() for t in batch])
            decisions = [torch.cat([decide(reader,exact(vv),side) for vv in flat.split(32)])
                         .reshape(len(batch),len(obs)) for _,reader,exact,_ in refs]
            hit = torch.stack([d==d[:1] for d in decisions],-1)
            if smoke:
                if not flat.isfinite().all() or not changes.isfinite().all():
                    raise FloatingPointError("Nonfinite simulation")
                return
            results.append((mse,changes,hit))
        mse,changes,hit = (torch.cat(t,1) for t in zip(*results))
        for i,k in enumerate(keys[1:],1):
            for r in range(5):
                m = index==r
                old,new = hit[1,m],hit[i,m]
                rows.append(dict(view=v,mode=k,rx=int(labels[r]),n=int(m.sum()),
                     agree=new.sum(0).tolist(),gain=(new&~old).sum(0).tolist(),
                     harm=(old&~new).sum(0).tolist(),all_agree=int(new.all(1).sum()),
                     primary_only=int((new[:,0]&~new[:,1]&~new[:,2]).sum()),
                     mse=float(mse[i,m].mean()),change=float(changes[i,m].mean())))
        print("HELD",side,v,len(rows),flush=True)
    return dict(side=side,reader_order=[a[0] for a in refs],by_rx=rows)


def fit(side,smoke=False):
    start = time.monotonic()
    ids = direct.physical(side)
    src = b.source_parent(side)
    mates = np.load(src/"mate.npy",allow_pickle=False)
    groups = load_order(side,src,mates,b.ROLES[side][0])[0]
    labels,index = np.unique(groups,return_inverse=True)
    if len(labels)!=q.FOLDS:
        raise ValueError("Unexpected source receivers")
    index = torch.tensor(index.tolist(),dtype=torch.long)
    parent = dev.backbone(side,q.PARENT).cuda().eval().requires_grad_(False)
    refs = readers(side)
    guards = [FrozenStudy("FG04") for _ in refs]
    for guard,(_,m,_,_) in zip(guards,refs,strict=True):
        guard.begin_reader(m)
    total = None
    for j in range(1 if smoke else 16):
        item = bank.source(side,j,ids)
        if smoke:
            with torch.no_grad():
                sample = item["data"]["y"][:4].cuda()
                torch.testing.assert_close(parent(sample),item["data"]["final"][:4].cuda(),atol=.002,rtol=.002)
        design = compute(side,item,refs[:2],smoke)
        stat = torch.stack([q.moments(d,index[item["ids"]].cuda()) for d in design])
        total = stat if total is None else total+stat
        del item,design,stat
        print("SOURCE",side,j+1,3900,flush=True)
    n = 3900 if smoke else 62400
    solutions = (q.solve(total[0],n),q.solve(total.mean(0),n))
    models = {}
    for k in q.KEYS:
        models[k] = q.Recovery(k,parent,b.N[side]).cuda().eval()
        models[k].coeff.copy_(solutions[int(q.CONFIG[k][0])])
    elapsed = time.monotonic()-start
    if smoke:
        batch = q.grouped(models,sample)
        for k,net in models.items():
            with torch.no_grad():
                torch.testing.assert_close(net(sample[:1]),batch[k][:1],atol=.001,rtol=.001)
                if net.coeff.abs().max()<=0:
                    raise ValueError("Inactive slope fit")
    held = diagnostic(side,models,refs,labels,smoke)
    for guard,(_,m,_,_) in zip(guards,refs,strict=True):
        guard.end_reader(m)
    if smoke:
        b.save(ROOT/side/"source.json",dict(side=side,parent=q.PARENT,target_reads=0,
               U_label_reads=0,reserved_MiB=torch.cuda.max_memory_reserved()//2**20))
        print("REAL_CHECKPOINT_NO_QUERY_PASS",side,flush=True)
        return
    b.save(ROOT/side/"transfer.json",held)
    for k,net in models.items():
        d = ROOT/side/k
        d.mkdir()
        net.cpu()
        export(d/"final.pt",net)
        b.save(d/"frozen.json",dict(**signature(side,k),**size(net),fit_seconds=elapsed,
               file_bytes=(d/"final.pt").stat().st_size,peak_MiB=torch.cuda.max_memory_reserved()//2**20,
               fitted_values=net.coeff.numel(),omitted_rx=labels.tolist()))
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
        dispatch(ROOT,tasks(),2*len(q.KEYS),"reader_transfer_run.py","reader_transfer_run.py",set,dev.Capacity(required))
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
