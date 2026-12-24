"""Four matched phase-registered views of frozen BTL1, one observed IQ packet."""
import sys
import time
import numpy as np
import torch

import coherent_phase as q
import band_repair_run as dev
from band_repair_run import b, policy, export, load, size, direct, dispatch, large
from cross_equalizer import rms, distance, advance
from reader_transfer_run import readers
from frozen_guide_run import FrozenStudy
from predict import decide

ROOT = b.RUNS/"20261224-phase1-iq-coherent-phase-wisig-lora-m8-r01"
PRIOR = b.RUNS/"20261224-phase1-iq-phase-projection-wisig-lora-m8-r01"


def signature(side,k):
    if side not in b.SIDES or k not in q.KEYS:
        raise ValueError("Invalid phase trial")
    return dict(side=side,key=k,recipe=list(q.CONFIG[k]),parent_key=q.PARENT,
                parent=str(dev.BASES[q.PARENT]/side/q.PARENT/"final.pt"),target_reads=0,
                U_label_reads=0,f_updated=False,new_steps=0,trainable=0,
                source_only_diagnostics=300,rotations=4,tolerance=q.TOL)


def restore(side,k):
    d = ROOT/side/k
    meta = b.read(d/"frozen.json")
    if (any(meta.get(t)!=v for t,v in signature(side,k).items())
            or meta["file_bytes"]!=(d/"final.pt").stat().st_size):
        raise ValueError("Wrong projection or checkpoint")
    core = large.q.Factor(q.PARENT,b.N[side])
    model = load(d/"final.pt",q.Recovery(k,core,b.N[side])).eval().requires_grad_(False)
    if any(meta[field]!=v for field,v in size(model).items()):
        raise ValueError("Wrong deployment size")
    return model


@torch.no_grad()
def prepare(side):
    source = np.load(b.source_parent(side)/"R0"/(b.VIEWS[1]+".npy"),mmap_mode="r",allow_pickle=False)
    x = b.tensor(source[:24 if side=="lora" else 256,0])
    ref,exact,_ = b.get_reader(side)
    backbone = dev.backbone(side,q.PARENT).cuda().eval()
    models = {k:q.Recovery(k,backbone,b.N[side]) for k in q.KEYS}
    answers = q.grouped(models,x)
    for k,m in models.items():
        torch.testing.assert_close(answers[k][:4],m(x[:4]),atol=.001,rtol=.001)
        torch.testing.assert_close(answers[k][:1],m(x[:1]),atol=.001,rtol=.001)
        decide(ref,exact(answers[k][:4]),side)
    b.save(ROOT/side/"source.json",dict(side=side,parent=q.PARENT,target_reads=0,
           U_label_reads=0,reserved_MiB=torch.cuda.max_memory_reserved()//2**20))
    print("REAL_CHECKPOINT_NO_QUERY_PASS",side,q.PARENT,flush=True)


@torch.no_grad()
def freeze(side):
    start = time.monotonic()
    name = q.PARENT
    backbone = dev.backbone(side,name).cuda().eval()
    keys = q.KEYS
    refs = readers(side)
    guards = [FrozenStudy("FG04") for _ in refs]
    for guard,(_,ref,_,_) in zip(guards,refs,strict=True):
        guard.begin_reader(ref)
    ids = b.held_ids(side)
    waves,groups,_ = b.roles(side,"U_s")
    labels,which = np.unique(groups[ids],return_inverse=True)
    if len(np.unique(ids))!=300 or np.bincount(which).tolist()!=[60]*5:
        raise ValueError("Invalid source-only evaluation set")
    rx = torch.tensor(which.tolist(),device="cuda")
    x = b.tensor(waves[ids])
    x = x/rms(x)
    results = []
    for view in b.VIEWS:
        if view=="clean":
            y = s = x
        else:
            a = np.load(b.source_parent(side)/"R0"/(view+".npy"),mmap_mode="r",allow_pickle=False)
            y,s = b.tensor(a[:,0]),b.tensor(a[:,1])
        parts = []
        for clean,obs,signal in zip(x.split(24),y.split(24),s.split(24),strict=True):
            terms = q.phases(backbone,obs,4)
            z = terms[:,0]
            outs = q.evaluate(terms,keys)
            versions = (z,*[outs[k] for k in keys])
            batch = torch.cat([clean,*versions])
            matches = []
            for _,ref,exact,_ in refs:
                pred = torch.cat([decide(ref,exact(v),side) for v in batch.split(32)]).reshape(6,len(obs))
                matches.append(pred[1:]==pred[:1])
            hit = torch.stack(matches,-1)
            anchor = advance(signal) if view!="clean" and side=="wisig" else signal
            error = torch.stack([distance(t,clean,anchor) for t in versions])
            change = torch.stack([(rms(t-z)/rms(z)).flatten() for t in versions])
            ref,delta = q.phase_register(terms)
            gw,lw = q.reliability(ref,delta)
            stats = torch.stack((gw.mean((1,2)),lw.mean((1,2)),(gw*lw).mean((1,2))))
            parts.append((hit,error,change,stats))
        hit,error,change,stats = (torch.cat(t,1) for t in zip(*parts))
        if not (error.isfinite().all() and change.isfinite().all() and stats.isfinite().all()):
            raise FloatingPointError("Nonfinite phase correction")
        for r in range(5):
            mask = rx==r
            before = hit[0,mask]
            for i,k in enumerate((name,*keys)):
                new = hit[i,mask]
                results.append(dict(view=view,model=k,rx=int(labels[r]),n=int(mask.sum()),
                    agree=new.sum(0).tolist(),gain=(new&~before).sum(0).tolist(),
                    harm=(before&~new).sum(0).tolist(),all_agree=int(new.all(1).sum()),
                    mse=float(error[i,mask].mean()),change=float(change[i,mask].mean()),
                    global_weight=float(stats[0,mask].mean()),local_weight=float(stats[1,mask].mean()),
                    joint_weight=float(stats[2,mask].mean())))
        print("HELD",side,name,view,flush=True)
    for guard,(_,m,_,_) in zip(guards,refs,strict=True):
        guard.end_reader(m)
    elapsed = time.monotonic()-start
    b.save(ROOT/side/(name+".json"),dict(side=side,parent=name,reader_order=[a[0] for a in refs],
           by_rx=results))
    backbone.cpu()
    for k in keys:
        model = q.Recovery(k,backbone,b.N[side]).eval()
        d = ROOT/side/k
        d.mkdir()
        export(d/"final.pt",model)
        b.save(d/"frozen.json",dict(**signature(side,k),**size(model),fit_seconds=0.,
                diagnostic_seconds=elapsed,file_bytes=(d/"final.pt").stat().st_size,
                peak_MiB=torch.cuda.max_memory_reserved()//2**20))
        print("FROZEN",side,k,flush=True)


def tasks():
    jobs = []
    for side in ("lora","wisig"):
        def add(stage,key,deps,files):
            jobs.append((side+"-"+stage+"-"+key,stage,[stage,side,key],[side+"-"+s for s in deps],
                         [ROOT/side/f for f in files]))
        add("prepare","source",[],["source.json"])
        add("fit","G0",["prepare-source"],[k+"/frozen.json" for k in q.KEYS])
        add("predict","G0",["fit-G0"],[k+"/complete.json" for k in q.KEYS])
        for k in q.KEYS:
            add("score",k,["predict-G0"],[k+"/paired.json"])
    return jobs


def required(stage,side):
    return 7700 if side=="lora" else 4900


class Capacity(dev.Capacity):
    def __call__(self,job,running):
        cards = super().__call__(job,running)
        if cards and (PRIOR/"state.json").is_file() and not (PRIOR/"finished.json").exists():
            state = b.read(PRIOR/"state.json")
            # The phase-only comparison retains priority for all of its GPU jobs.
            if any("-score-" not in k for k in state["pending"]):
                return []
            busy = {card for _,card in state["running"].values()}
            return [g for g in cards if g not in busy]
        return cards


if __name__=="__main__":
    if len(sys.argv)==1:
        dispatch(ROOT,tasks(),8,"coherent_phase_run.py","coherent_phase_run.py",set,Capacity(required))
    else:
        policy()
        mode,side,key = sys.argv[1:]
        if [mode,side,key] not in [job[2] for job in tasks()]:
            raise ValueError("Unknown phase study")
        if mode=="score":
            dev.score_one(side,key,folder=ROOT,keys=q.KEYS)
        else:
            if side=="wisig":
                import rx_run
                rx_run.bind()
            if mode=="prepare":
                prepare(side)
            elif mode=="fit":
                freeze(side)
            else:
                direct.predict(side,int(key[1:]),root=ROOT,recipe=q,loader=restore)
