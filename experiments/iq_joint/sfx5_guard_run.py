"""Source-only channel regression and late-policy KD. Frozen same-row prediction."""
import copy
import sys
import time
import subprocess

import numpy as np
import torch

import bindings as b
import lcd6_shared_run as r
import sfx5_guard as d
import sfx5_mobile_run as bank
from sfx5_asym_run import parent
from lcd6_shared_dispatch import dispatch
from lcf_prune_run import stats,benchmark
from fit import load,export,policy
from frozen_guide_run import FrozenStudy
from predict import decide
from sample_field import rms
from panel import PANEL
from joint_response import CONTROL

ROOT = b.RUNS/"20261221-phase1-sfx5-decision-guard-wisig-lora-m24-r01"
SEED = 2026122191
EPOCHS = 6
COUNTS = (14089024,14073544,13918544,13712304,13557304,13299184,
          13712304,13557304,13299184,13213384,13041784,12827284)


def signature(side,k):
    if side not in b.SIDES or k not in d.KEYS:
        raise ValueError("Invalid arm or source")
    return dict(side=side,key=k,parent=str(r.ROOT/side/"SFX5"/"final.pt"),
                widths=list(d.CONFIG[k][:3]),seed=SEED,steps=EPOCHS*100 if d.CONFIG[k][3] else 0,
                target_reads=0,U_label_reads=0,f_updated=False)


def validate(side,k,meta):
    if (any(meta.get(t)!=v for t,v in signature(side,k).items())
            or meta["parameters"]!=COUNTS[d.KEYS.index(k)]):
        raise ValueError("Student side, parent, budget or shape mismatch")


def freeze(side,k,net,history,start):
    path = ROOT/side/k
    path.mkdir()
    net.eval().requires_grad_(False).cpu()
    export(path/"final.pt",net)
    meta = dict(**signature(side,k),**stats(net),history=history,names=("distill","gradient"),
                file_bytes=(path/"final.pt").stat().st_size,fit_seconds=time.monotonic()-start,
                trainable=sum(p.numel() for p in net.base.head.parameters()) if history else 0,
                peak_MiB=torch.cuda.max_memory_allocated()//2**20)
    validate(side,k,meta)
    b.save(path/"frozen.json",meta)
    print("FROZEN",side,k,meta["parameters"],flush=True)


def restore(side,k):
    path = ROOT/side/k
    validate(side,k,b.read(path/"frozen.json"))
    return load(path/"final.pt",d.skeleton(k,b.N[side])).requires_grad_(False).eval()


def source_rx():
    # Each 300-packet shard has two blocks: five ordered receivers x 30 packets.
    g = torch.arange(5).repeat_interleave(30).repeat(2)
    return torch.cat((g.repeat_interleave(6).repeat(2),g))


def eligible(received,teacher):
    correct,total = int(received),int(teacher)
    # Relative loss of at most 0.01%, evaluated as integers on each dataset.
    return 10000*(total-correct)<=total


def select(results,keys,anchor):
    legal = [k for k in keys if all(eligible(results[s][k],anchor[s]) for s in b.SIDES)]
    return min(legal,key=lambda k:(COUNTS[d.KEYS.index(k)],
               -min(results[s][k]/anchor[s] for s in b.SIDES),k)) if legal else None


def prepare(side):
    start = time.monotonic()
    info = b.read(bank.ROOT/side/"source.json")
    if (info["side"]!=side or info["teacher"]!=str(r.ROOT/side/"SFX5")
            or info["target_reads"] or info["U_label_reads"] or info["packets"]!=2400):
        raise ValueError("Unverified teacher bank")
    ids = r.bank.ids_for(side)
    physical = torch.cat([bank.physical_ids(i,ids) for i in range(8)])
    if physical.unique().numel()!=2400 or int(physical.min())<b.ROLES[side][0]:
        raise ValueError("Not a disjoint U bank")
    q = bank.bank(side,0,ids)
    teacher = parent(side).cuda()
    ix = torch.arange(0,900,45)
    y = q["data"]["y"][ix].cuda()
    with torch.no_grad():
        gold = teacher(y)
        common = teacher.base.common(y)
        _,_,x,_,ref = teacher.base.design(common)
        target = teacher.base.head(x,ref)
        for k in d.KEYS[:2]:
            model = d.compress(copy.deepcopy(teacher).cpu(),k).cuda()
            torch.testing.assert_close(gold,model(y),rtol=.001,atol=.001)
            freeze(side,k,model,[],start)
    mask = source_rx()[ix].to(x.device)
    # The probe is discarded; no state from the smoke is inherited.
    gram = d.calibration(teacher.base,x,ref,mask)
    probe = d.compress(copy.deepcopy(teacher).cpu(),d.KEYS[-1],gram).cuda()
    head = probe.base.head.requires_grad_(True)
    loss = d.objective(head(x,ref),target,mask)
    loss.backward()
    if d.clip_folds(head).min()<=0 or any(t.grad is not None for t in teacher.parameters()):
        raise ValueError("Invalid student gradient")
    with torch.no_grad():
        torch.testing.assert_close(d.finish(probe,common,y),probe(y),rtol=.001,atol=.001)
    print("REAL_CHECKPOINT_NO_QUERY_PASS",side,float(loss),flush=True)
    b.save(ROOT/side/"source.json",dict(**info,used=2400))


@torch.no_grad()
def extract(side,part):
    start = time.monotonic()
    teacher = parent(side).cuda()
    ids = r.bank.ids_for(side)
    for j in (part,part+4):
        q = bank.bank(side,j,ids)
        cache = []
        for wave in q["data"]["y"].split(32 if side=="lora" else 128):
            common = teacher.base.common(wave.cuda())
            _,_,x,_,ref = teacher.base.design(common)
            cache.append((x.cpu(),ref.cpu(),teacher.base.head(x,ref).transpose(0,1).cpu()))
        x,ref,scores = [torch.cat(t) for t in zip(*cache,strict=True)]
        if (len(x)!=3900 or not x.isfinite().all() or not scores.isfinite().all()
                or not torch.all((ref==0)|(ref==CONTROL))):
            raise ValueError("Invalid policy bank")
        with (ROOT/side/f"policy{j}.pt").open("xb") as f:
            torch.save(dict(side=side,index=j,ids=q["ids"],x=x,ref=ref,scores=scores),f)
        print("SOURCE",side,j,len(x),round(time.monotonic()-start,2),flush=True)


def train(side,group):
    start = time.monotonic()
    torch.manual_seed(SEED)
    ids = r.bank.ids_for(side)
    blocks = []
    for j in range(8):
        obj = torch.load(str(ROOT/side/f"policy{j}.pt"),map_location="cpu",weights_only=True,mmap=True)
        if obj["side"]!=side or obj["index"]!=j or not torch.equal(obj["ids"],bank.physical_ids(j,ids)):
            raise ValueError("Source identity or order changed")
        blocks.append(obj)
    x,ref,scores = [torch.cat([q[t] for q in blocks]).cuda() for t in ("x","ref","scores")]
    target = scores.transpose(0,1)
    rx = source_rx().repeat(8).cuda()
    teacher = parent(side)
    gram = d.calibration(copy.deepcopy(teacher.base).cuda(),x,ref,rx)
    trained = {}
    for k in d.GROUPS[group]:
        net = d.compress(copy.deepcopy(teacher),k,gram)
        history = []
        state,stream,_,kd = d.CONFIG[k]
        if kd:
            if (state,stream) not in trained:
                optimized,history = d.train_head(net.base.head.cuda(),x,ref,rx,target,SEED,EPOCHS)
                trained[state,stream] = (optimized.cpu(),history)
            net.base.head,history = trained[state,stream]
        freeze(side,k,net,history,start)


@torch.no_grad()
def predict(side,g):
    models = {k:restore(side,k).cuda() for k in d.GROUPS[g]}
    predict_group(side,g,models,ROOT,lambda net,y:net.base.common(y),d.finish)


@torch.no_grad()
def predict_group(side,g,models,root,prefix,finish):
    teacher = parent(side).cuda()
    reader,exact,_ = b.get_reader(side)
    guard = FrozenStudy("FG04")
    guard.begin_reader(reader)
    sample = np.load(b.source_parent(side)/"R0"/(b.VIEWS[1]+".npy"),mmap_mode="r",allow_pickle=False)
    y = b.tensor(sample[:36,0])
    common = prefix(next(iter(models.values())),y[:8])
    for net in models.values():
        torch.testing.assert_close(net(y[:8]),finish(net,common,y[:8]),atol=.0001,rtol=.0001)
    cost = benchmark({"SFX5":teacher,**models},y,exact,reader,side)
    for k,net in models.items():
        path = root/side/k
        b.save(path/"cost.json",dict(gpu=torch.cuda.get_device_name(),measurements={"SFX5":cost["SFX5"],k:cost[k]},
                                   warmup=4,n=32,peak_MiB=torch.cuda.max_memory_allocated()//2**20))
        b.save(path/"held.json",r.held(side,teacher,net,reader,exact))
    guard.end_reader(reader)
    del teacher
    start = time.monotonic()
    first = next(iter(models.values()))
    outputs = {k:{} for k in models}
    for name,view,waves,ids in b.observed(side,panel=True):
        records = {k:[] for k in models}
        batch = 32 if side=="lora" else 256
        for i in range(0,len(waves),batch):
            y = b.tensor(waves[i:i+batch])
            raw = decide(reader,exact(y),side)
            common = prefix(first,y)
            for k,model in models.items():
                z = finish(model,common,y)
                pred = decide(reader,exact(z),side)
                delta = (z-y).abs().square().mean(1).sqrt()/rms(y).flatten()
                records[k].append(torch.stack((raw,pred,delta),1).cpu())
        for k,out in outputs.items():
            out[name+"__"+view] = np.asarray(torch.cat(records[k]).tolist(),dtype=np.float32)
            if view=="clean":
                out[name+"__ids"] = ids
        print("PREDICT",side,g,name,view,len(waves),round(time.monotonic()-start,2),flush=True)
    guard.end_reader(reader)
    for k,out in outputs.items():
        dest = root/side/k
        with (dest/"predictions.npz").open("xb") as f:
            np.savez_compressed(f,**out)
        b.save(dest/"complete.json",dict(side=side,arm=k,views=list(b.VIEWS),modes=["raw","restored"],
               panel=PANEL,truth_read=False,seconds=time.monotonic()-start))
    print("PREDICTIONS_FROZEN",side,g,flush=True)


def tasks():
    rows = []
    for side in ("lora","wisig"):
        def add(stage,key,deps,files):
            rows.append((side+"-"+stage+"-"+key,stage,[stage,side,key],[side+"-"+x for x in deps],
                         [ROOT/side/f for f in files]))
        add("prepare","source",[],["source.json",*[k+"/frozen.json" for k in d.GROUPS[0]]])
        for j in range(4):
            add("fit","source"+str(j),["prepare-source"],[f"policy{j}.pt",f"policy{j+4}.pt"])
        for g,keys in enumerate(d.GROUPS):
            if g:
                add("fit",str(g),["fit-source"+str(j) for j in range(4)],[k+"/frozen.json" for k in keys])
            add("predict",str(g),["fit-"+str(g)] if g else ["prepare-source"],[k+"/complete.json" for k in keys])
            for k in keys:
                add("score",k,["predict-"+str(g)],[k+"/paired.json"])
        add("score","pairs",["score-"+k for k in d.KEYS],["contrasts.json"])
    return rows


def required(stage,side):
    if stage=="prepare":
        return 4000
    if stage=="predict":
        return 5200 if side=="lora" else 3600
    return 5300


def gpu_choices(job,running):
    _,stage,(_,side,_),_,_ = job
    def query(label):
        text = subprocess.check_output(["nvidia-smi","--query-"+label,
                   "--format=csv,noheader,nounits"],text=True)
        return [[t.strip() for t in row.split(",")] for row in text.splitlines() if row.strip()]
    # Reserve the unallocated portion of each just-started job. Existing processes
    # on every visible card already count towards nvidia-smi's free memory.
    apps = query("compute-apps=pid,used_memory")
    usage = {int(pid):int(mb) for pid,mb in apps if pid.isdigit() and mb.isdigit()}
    choices = []
    need = required(stage,side)
    for idx,free,busy in query("gpu=index,memory.free,utilization.gpu"):
        card = int(idx)
        spare = int(free)
        count = 0
        for name,(proc,assigned,_,_) in running.items():
            if assigned==card:
                who,mode,_ = name.split("-",2)
                spare -= max(0,required(mode,who)-usage.get(proc.pid,0))
                count += 1
        if spare>=need:
            choices.append((count,int(busy)//25,-spare,card))
    return [v[-1] for v in sorted(choices)]


if __name__=="__main__":
    if len(sys.argv)==1:
        dispatch(ROOT,tasks(),24,"sfx5_guard_run.py","sfx5_guard_run.py",set,gpu_choices)
    else:
        policy()
        stage,side,key = sys.argv[1:]
        if side not in b.SIDES:
            raise ValueError("Unknown source")
        if stage=="score":
            from score_lcd6_shared import run
            run(side,key,ROOT,d.KEYS,controls=("SFX5",))
        else:
            if side=="wisig":
                import rx_run
                rx_run.bind()
            if stage=="prepare":
                prepare(side)
            elif stage=="fit" and key.startswith("source"):
                extract(side,int(key[-1]))
            elif stage=="fit":
                train(side,int(key))
            elif stage=="predict":
                predict(side,int(key))
            else:
                raise ValueError("Unexpected stage")
