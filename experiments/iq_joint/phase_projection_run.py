"""Test two and four exact phase rotations, without training or changing the backbone."""
import sys
import time
import numpy as np
import torch
import phase_projection as q
import band_repair_run as dev
from band_repair_run import b, policy, export, load, size, direct, dispatch, large
from cross_equalizer import rms, distance, advance
from reader_transfer_run import ROOT as RXT_ROOT, readers
from frozen_guide_run import FrozenStudy
from predict import decide

ROOT = b.RUNS/"20261224-phase1-iq-phase-projection-wisig-lora-m8-r01"


def signature(side,k):
    if side not in b.SIDES or k not in q.KEYS:
        raise ValueError("Invalid phase projection")
    parent,count = q.CONFIG[k]
    return dict(side=side,key=k,recipe=[parent,count],parent_key=parent,
                parent=str(dev.BASES[parent]/side/parent/"final.pt"),target_reads=0,
                U_label_reads=0,f_updated=False,new_steps=0,trainable=0,
                source_only_diagnostics=300,rotations=count)


def restore(side,k):
    d = ROOT/side/k
    meta = b.read(d/"frozen.json")
    if (any(meta.get(t)!=v for t,v in signature(side,k).items())
            or meta["file_bytes"]!=(d/"final.pt").stat().st_size):
        raise ValueError("Wrong parent or export")
    parent = q.CONFIG[k][0]
    core = dev.gain.q.EditBalance(parent,b.N[side]) if parent=="PGT2" else large.q.Factor(parent,b.N[side])
    model = load(d/"final.pt",q.Recovery(k,core,b.N[side])).eval().requires_grad_(False)
    if any(meta[field]!=v for field,v in size(model).items()):
        raise ValueError("Wrong deployment size")
    return model


@torch.no_grad()
def prepare(side):
    src = np.load(b.source_parent(side)/"R0"/(b.VIEWS[1]+".npy"),mmap_mode="r",allow_pickle=False)
    test = b.tensor(src[:24 if side=="lora" else 256,0])
    ref,exact,_ = b.get_reader(side)
    for g,name in enumerate(q.PARENTS):
        backbone = dev.backbone(side,name).cuda().eval()
        models = {k:q.Recovery(k,backbone,b.N[side]) for k in q.group_keys(g)}
        answers = q.grouped(models,test)
        for k,m in models.items():
            probe = test[:4]
            own = m(probe)
            torch.testing.assert_close(answers[k][:4],own,atol=.001,rtol=.001)
            torch.testing.assert_close(own[:1],m(probe[:1]),atol=.001,rtol=.001)
            phi = -1 if m.count==2 else 1j
            torch.testing.assert_close(m(phi*probe),phi*own,atol=.001,rtol=.001)
            decide(ref,exact(answers[k][:4]),side)
        print("REAL_CHECKPOINT_NO_QUERY_PASS",side,name,flush=True)
    b.save(ROOT/side/"source.json",dict(side=side,parents=list(q.PARENTS),target_reads=0,
           U_label_reads=0,reserved_MiB=torch.cuda.max_memory_reserved()//2**20))


@torch.no_grad()
def freeze(side,g):
    start = time.monotonic()
    name = q.PARENTS[g]
    backbone = dev.backbone(side,name).cuda().eval()
    keys = q.group_keys(g)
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
            half = terms[:,:2].mean(1)
            full = terms.mean(1)
            trio = (z,half,full)
            batch = torch.cat([clean,*trio])
            matches = []
            for _,ref,exact,_ in refs:
                pred = torch.cat([decide(ref,exact(v),side) for v in batch.split(32)]).reshape(4,len(obs))
                matches.append(pred[1:]==pred[:1])
            hit = torch.stack(matches,-1)
            anchor = advance(signal) if view!="clean" and side=="wisig" else signal
            error = torch.stack([distance(t,clean,anchor) for t in trio])
            change = torch.stack([(rms(t-z)/rms(z)).flatten() for t in trio])
            # Difference under a 90-degree input phase rotation, after undoing it.
            quadrant = (.5*(terms[:,2]+terms[:,3])-half).abs().square().mean(1).sqrt()
            faults = torch.stack(((rms(terms[:,2]-z)/rms(z)).flatten(),quadrant/rms(half).flatten()))
            parts.append((hit,error,change,faults))
        hit,error,change,faults = (torch.cat(t,1) for t in zip(*parts))
        if not (error.isfinite().all() and change.isfinite().all() and faults.isfinite().all()):
            raise FloatingPointError("Nonfinite phase reconstruction")
        for r in range(5):
            mask = rx==r
            before = hit[0,mask]
            for i,k in enumerate((name,*keys)):
                new = hit[i,mask]
                results.append(dict(view=view,model=k,rx=int(labels[r]),n=int(mask.sum()),
                    agree=new.sum(0).tolist(),gain=(new&~before).sum(0).tolist(),
                    harm=(before&~new).sum(0).tolist(),all_agree=int(new.all(1).sum()),
                    mse=float(error[i,mask].mean()),change=float(change[i,mask].mean()),
                    parent_phase_error=float(faults[0,mask].mean()),
                    two_phase_error=float(faults[1,mask].mean())))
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
        for i in (1,0):
            label = "G"+str(i)
            keys = q.group_keys(i)
            add("fit",label,["prepare-source"],[k+"/frozen.json" for k in keys])
            add("predict",label,["fit-"+label],[k+"/complete.json" for k in keys])
            for k in keys:
                add("score",k,["predict-"+label],[k+"/paired.json"])
    return jobs


def required(stage,side):
    return 7700 if side=="lora" else 4900


class Capacity(dev.Capacity):
    def __call__(self,job,running):
        cards = super().__call__(job,running)
        # The preceding trial has no GPU jobs left to dispatch. Its last
        # prediction retains its card until it exits.
        if cards and (RXT_ROOT/"state.json").is_file() and not (RXT_ROOT/"finished.json").exists():
            prior = b.read(RXT_ROOT/"state.json")
            busy = {card for _,card in prior["running"].values()}
            return [g for g in cards if g not in busy]
        return cards


if __name__=="__main__":
    if len(sys.argv)==1:
        dispatch(ROOT,tasks(),8,"phase_projection_run.py","phase_projection_run.py",set,Capacity(required))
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
                freeze(side,int(key[1:]))
            else:
                direct.predict(side,int(key[1:]),root=ROOT,recipe=q,loader=restore)
