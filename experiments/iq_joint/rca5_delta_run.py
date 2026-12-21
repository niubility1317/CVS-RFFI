"""Paired tests after source-only low-rank regression on RCA5 activations."""
import copy
import sys
import time

import torch

import bindings as b
import dcr4_rank_run as parent
import rca5_delta as d
import sfx5_guard_run as stage
from fit import policy, export, load
from lcd6_shared_dispatch import dispatch


ROOT = b.RUNS/"20261222-phase1-rca5-delta-wisig-lora-m40-r01"
SEED = parent.SEED


def signature(side,k):
    if side not in b.SIDES or k not in d.KEYS:
        raise ValueError("Unknown arm or dataset")
    return dict(side=side,key=k,parent=str(parent.ROOT/side/"RCA5"/"final.pt"),parent_key="RCA5",
                plan=list(d.PLANS[k]),seed=SEED,steps=0,calibration=832,
                target_reads=0,U_label_reads=0,f_updated=False)


def stats(model):
    # A reference module occurs in several paths of state_dict, but is stored only once.
    def count(net):
        return sum(p.numel() for p in net.parameters())
    lib = model.base.parent.library
    return dict(parameters=count(model),tc=count(lib.base.base.tc),edit=count(lib.base.base.net),
                heads=count(lib.heads),state_bytes=sum(t.numel()*t.element_size()
                for t in (*model.parameters(),*model.buffers())))


def validate(side,k,obj):
    if any(obj.get(t)!=v for t,v in signature(side,k).items()):
        raise ValueError("Different teacher, cohort or rank")


def restore(side,k):
    folder = ROOT/side/k
    info = b.read(folder/"frozen.json")
    validate(side,k,info)
    net = load(folder/"final.pt",d.build(k,b.N[side]))
    if any(info[name]!=n for name,n in stats(net).items()):
        raise ValueError("Wrong exported geometry")
    return net


def validate_cache(side,q,info):
    if (side not in b.SIDES or q["side"]!=side or info["side"]!=side or info["parent"]!="DCR4"
            or info["target_reads"] or info["U_label_reads"] or info["seed"]!=SEED
            or not torch.equal(q["ids"],parent.physical(side)) or len(q["y"])!=832
            or q["parent"]!="DCR4" or q["ids"].unique().numel()!=2400):
        raise ValueError("Wrong source cache")


@torch.no_grad()
def prepare(side):
    folder = parent.prev.prev.ROOTS["tc"]/side
    info = b.read(folder/"source.json")
    q = torch.load(str(folder/"source.pt"),map_location="cpu",weights_only=True,mmap=True)
    validate_cache(side,q,info)
    y = q["y"].cuda()
    model = parent.restore(side,"RCA5","ECA3").cuda()
    start = time.monotonic()
    values = d.calibrate(model,y)
    if not all(t.isfinite().all() for pair in values.values() for t in pair):
        raise ValueError("Nonfinite basis")
    trial = d.compress(model.cpu(),d.KEYS[-1],values).cuda()
    z = trial(y[:8])
    torch.testing.assert_close(z[:1],trial(y[:1]),rtol=.001,atol=.001)
    if not z.isfinite().all():
        raise ValueError("Nonfinite student")
    print("REAL_CHECKPOINT_NO_QUERY_PASS",side,len(values),stats(trial),flush=True)
    with (ROOT/side/"source.pt").open("xb") as f:
        torch.save(dict(side=side,parent="RCA5",ids=q["ids"],y=q["y"][:8].clone(),values=values),f)
    b.save(ROOT/side/"source.json",dict(side=side,parent="RCA5",observations=len(y),target_reads=0,
           U_label_reads=0,seconds=time.monotonic()-start,peak_MiB=torch.cuda.max_memory_reserved()//2**20))


def keys(group):
    if not 0<=group<len(d.KEYS)//2:
        raise ValueError("Unknown group")
    return d.KEYS[2*group:2*group+2]


@torch.no_grad()
def fit(side,group):
    teacher = parent.restore(side,"RCA5","ECA3")
    data = torch.load(str(ROOT/side/"source.pt"),map_location="cpu",weights_only=True,mmap=True)
    if (data["side"]!=side or data["parent"]!="RCA5" or len(data["y"])!=8
            or not torch.equal(data["ids"],parent.physical(side))):
        raise ValueError("Wrong calibrated basis")
    y = data["y"].cuda()
    for k in keys(group):
        start = time.monotonic()
        net = d.compress(copy.deepcopy(teacher),k,data["values"])
        folder = ROOT/side/k
        folder.mkdir()
        export(folder/"final.pt",net)
        before = stats(net)
        z = net.cuda()(y)
        reload = load(folder/"final.pt",d.build(k,b.N[side])).cuda()
        torch.testing.assert_close(z,reload(y),atol=.0001,rtol=.0001)
        if not z.isfinite().all() or stats(reload)!=before:
            raise ValueError("Nonfinite waveform or lost sharing")
        meta = dict(**signature(side,k),**before,history=[],names=[],trainable=0,
                    file_bytes=(folder/"final.pt").stat().st_size,
                    fit_seconds=time.monotonic()-start,peak_MiB=torch.cuda.max_memory_allocated()//2**20)
        validate(side,k,meta)
        b.save(folder/"frozen.json",meta)
        print("FROZEN",side,k,meta["parameters"],round(meta["fit_seconds"],2),flush=True)


def tasks():
    rows = []
    for side in ("lora","wisig"):
        def add(mode,key,deps,files):
            rows.append((side+"-"+mode+"-"+key,mode,[mode,side,key],
                         [side+"-"+x for x in deps],[ROOT/side/f for f in files]))
        add("prepare","source",[],["source.json"])
        for g in range(len(d.KEYS)//2):
            group = keys(g)
            add("fit",str(g),["prepare-source"],[k+"/frozen.json" for k in group])
            add("predict",str(g),["fit-"+str(g)],[k+"/complete.json" for k in group])
            for k in group:
                add("score",k,["predict-"+str(g)],[k+"/paired.json"])
        add("score","pairs",["score-"+k for k in d.KEYS],["contrasts.json"])
    return rows


if __name__=="__main__":
    if len(sys.argv)==1:
        dispatch(ROOT,tasks(),40,"rca5_delta_run.py","rca5_delta_run.py",set,stage.gpu_choices)
    else:
        policy()
        mode,side,key = sys.argv[1:]
        if side not in b.SIDES:
            raise ValueError("Unknown side")
        if mode=="score":
            from score_lcd6_shared import run
            run(side,key,ROOT,d.KEYS,controls=("SFX5",))
        else:
            if side=="wisig":
                import rx_run
                rx_run.bind()
            if mode=="prepare":
                prepare(side)
            elif mode=="fit":
                fit(side,int(key))
            elif mode=="predict":
                g = int(key)
                models = {k:restore(side,k).cuda() for k in keys(g)}
                stage.predict_group(side,g,models,ROOT,d.source.Recovery.prefix,d.source.Recovery.finish)
            else:
                raise ValueError("Invalid operation")
