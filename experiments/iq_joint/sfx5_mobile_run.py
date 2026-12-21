"""Source-only full-chain distillation into a single native-IQ student."""
import copy
import sys
import time

import torch
from torch import nn

import bindings as b
import lcd6_shared_run as r
import sfx5_mobile as m
from fit import policy,load,export
from frozen_guide_run import FrozenStudy
from lcd6_shared_dispatch import dispatch
from sfx5_asym_run import parent, ROOT as OLDER

ROOT = b.RUNS / "20261221-phase1-sfx5-submillion-wisig-lora-m8-r01"
SEED = 2026122184
EPOCHS = 5
STEPS = EPOCHS*600
NAMES = ("total","wave","tc","clean","edits","latent","risk","injury","gradient")


def signature(side,key):
    if side not in b.SIDES or key not in m.KEYS:
        raise ValueError("Unknown source or student")
    depth,features,guide = m.CONFIG[key]
    return dict(side=side,key=key,parent=str(r.ROOT/side/"SFX5"/"final.pt"),
                seed=SEED,depth=depth,features=features,guide=guide,rank=m.RANK,
                steps=STEPS,packets=2400,source_observations=31200,
                target_reads=0,U_label_reads=0,f_updated=False)


def validate(side,key,meta):
    expected = signature(side,key)
    if (any(meta.get(k)!=v for k,v in expected.items()) or meta["parameters"]>=1000000
            or meta["real_scalars"]>=1000000 or meta["parameters"]<=0):
        raise ValueError("Wrong inheritance, budget or data")


def draw(side,j,assigned):
    # Two consecutive, disjoint 150-packet physical blocks in every R148 shard.
    blocks = r.bank.cache(side,j,assigned[j])
    pieces = [r.select_packets(blocks[r.bank.schedule(True,e,j)[0]],j) for e in (0,1)]
    ids = torch.cat([z for _,_,z in pieces])
    expected = physical_ids(j,assigned)
    if not torch.equal(ids,expected) or ids.unique().numel()!=300:
        raise ValueError("Physical source assignment mismatch")
    y = torch.cat([a[start:start+900] for start in (0,900) for a,_,_ in pieces])
    clean = torch.cat([x for _,x,_ in pieces])
    return torch.cat((y,clean)),clean,ids


def physical_ids(j,assigned):
    parts = r.bank.pieces(assigned[j])
    return torch.cat([torch.tensor(parts[r.bank.schedule(True,e,j)[0]].tolist(),dtype=torch.long)
                      for e in (0,1)])


def batches(gen):
    noisy = torch.randperm(1800,generator=gen).reshape(75,24)
    plain = torch.randperm(300,generator=gen).reshape(75,4)
    for n,c in zip(noisy,plain,strict=True):
        yield torch.cat((n,n+1800,c+3600)),torch.cat((n//6,n//6,c))


@torch.no_grad()
def activation_moments(teacher,y):
    values = []
    hooks = []
    def hook(i):
        def observe(layer,args):
            x = args[0].movedim(1,-1).flatten(0,-2)
            x = nn.functional.pad(x[::max(1,len(x)//8192)],(0,1),value=1.)
            g = (x.T@x).double()
            values[i] = g if values[i] is None else values[i]+g
        return observe
    cycle = m.core(teacher).tc.prior.cycle
    try:
        for layer in cycle.layers:
            for mod in (layer.mlp[3],layer.local[3]):
                hooks.append(mod.register_forward_pre_hook(hook(len(values))))
                values.append(None)
        for part in y.split(32):
            cycle(part.cuda())
    finally:
        for h in hooks:
            h.remove()
    return [v.cpu() for v in values]


def adapter():
    return nn.Linear(m.WIDTH,128).cuda()


def smoke(side,teacher,y,x,grams):
    ref,exact,transform = b.get_reader(side)
    guard = FrozenStudy("FG04")
    guard.begin_reader(ref)
    ix,clean = next(batches(torch.Generator().manual_seed(SEED)))
    raw = y[ix].cuda()
    data = dict(y=raw,clean=x[clean].cuda(),**m.targets(teacher,raw))
    for k in ("SMD2","SMD3"):
        model = m.initialize(teacher,k,b.N[side],grams).cuda()
        dims = m.size(model)
        validate(side,k,dict(**signature(side,k),**dims))
        with torch.no_grad():
            z = model(raw)
            torch.testing.assert_close(z[:1],model(raw[:1]),atol=.001,rtol=.001)
            r.decide(ref,exact(z),side)
        layer = adapter()
        loss,values = m.loss(model,k,layer,data,ref,transform,side,True)
        loss.backward()
        grad = nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        if not values.isfinite().all() or grad<=0 or any(p.grad is not None for p in teacher.parameters()):
            raise ValueError("Invalid gradient through compact student")
        print("REAL_CHECKPOINT_NO_QUERY_PASS",side,k,dims,float(grad),flush=True)
        del model,layer,loss
    guard.end_reader(ref)


def prepare(side):
    teacher = parent(side).cuda()
    start = time.monotonic()
    assigned = r.bank.ids_for(side)
    all_ids = torch.cat([physical_ids(j,assigned) for j in range(8)])
    if all_ids.unique().numel()!=2400 or int(all_ids.min())<b.ROLES[side][0]:
        raise ValueError("Source packets must be distinct U")
    for j in range(8):
        y,x,ids = draw(side,j,assigned)
        if j==0:
            ix = torch.cat([u for u,_ in list(batches(torch.Generator().manual_seed(SEED)))[:8]])
            grams = activation_moments(teacher,y[ix])
            smoke(side,teacher,y,x,grams)
            with (ROOT/side/"moments.pt").open("xb") as f:
                torch.save(grams,f)
        parts = []
        for chunk in y.split(32 if side=="lora" else 128):
            result = m.targets(teacher,chunk.cuda())
            parts.append({k:t.cpu() for k,t in result.items()})
        labels = {k:torch.cat([z[k] for z in parts]) for k in parts[0]}
        if any(len(t)!=3900 or not t.isfinite().all() for t in labels.values()):
            raise ValueError("Teacher waveform cache failed")
        with (ROOT/side/f"pairs{j}.pt").open("xb") as f:
            torch.save(dict(side=side,j=j,teacher=str(r.ROOT/side/"SFX5"),ids=ids,
                            x=x,data=dict(y=y,**labels)),f)
        print("SOURCE",side,j,len(y),round(time.monotonic()-start,1),flush=True)
        del parts,labels
    b.save(ROOT/side/"source.json",dict(side=side,packets=len(all_ids),source_observations=31200,
           teacher=str(r.ROOT/side/"SFX5"),target_reads=0,U_label_reads=0))


def bank(side,j,assigned):
    q = torch.load(str(ROOT/side/f"pairs{j}.pt"),map_location="cpu",weights_only=True,mmap=True)
    if (q["side"]!=side or q["j"]!=j or q["teacher"]!=str(r.ROOT/side/"SFX5")
            or not torch.equal(q["ids"],physical_ids(j,assigned))):
        raise ValueError("Wrong source cache or teacher")
    return q


def fit(side,k):
    start = time.monotonic()
    info = b.read(ROOT/side/"source.json")
    if (info["side"]!=side or info["packets"]!=2400 or info["source_observations"]!=31200
            or info["target_reads"] or info["U_label_reads"]):
        raise ValueError("Unexpected source budget")
    _,features,guide = m.CONFIG[k]
    torch.manual_seed(SEED)
    gen = torch.Generator().manual_seed(SEED)
    grams = torch.load(ROOT/side/"moments.pt",map_location="cpu",weights_only=True)
    net = m.initialize(parent(side),k,b.N[side],grams).cuda()
    for mod in (net.encoder.front,net.encoder.timing,net.encoder.channel):
        mod.requires_grad_(False)
    aux = adapter() if features else None
    late = list(net.edit.parameters())+list(net.corrections.parameters())
    if features:
        late += list(aux.parameters())
    inherited = [p for p in net.encoder.parameters() if p.requires_grad]
    params = inherited+late
    opt = torch.optim.AdamW([dict(params=inherited,lr=.00012),dict(params=late,lr=.0004)],
                             weight_decay=.001,fused=True)
    clock = torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.00001)
    reader = transform = None
    if guide:
        reader,_,transform = b.get_reader(side)
        guard = FrozenStudy("FG04")
        guard.begin_reader(reader)
    ids = r.bank.ids_for(side)
    steps,history = 0,[]
    for ep in range(EPOCHS):
        meter = torch.zeros(len(NAMES),device="cuda")
        for j in torch.randperm(8,generator=gen).tolist():
            q = bank(side,j,ids)
            for ix,clean in batches(gen):
                data = {name:t.index_select(0,ix).cuda() for name,t in q["data"].items()
                        if features or name not in ("features","edits")}
                data["clean"] = q["x"][clean].cuda()
                opt.zero_grad(set_to_none=True)
                loss,values = m.loss(net,k,aux,data,reader,transform,side,guide and ep>=2)
                loss.backward()
                norm = nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
                if not values.isfinite().all():
                    raise FloatingPointError("Invalid compact model loss")
                opt.step()
                clock.step()
                steps += 1
                meter += torch.cat((values,norm.view(1)))
                if steps in (1,10) or steps%300==0:
                    print("FIT",side,k,steps,values.tolist(),round(time.monotonic()-start,2),flush=True)
            del q
        history.append((meter/600).tolist())
    if steps!=STEPS:
        raise ValueError("Training steps missing")
    if guide:
        guard.end_reader(reader)
    dest = ROOT/side/k
    dest.mkdir()
    net.eval().requires_grad_(False).cpu()
    export(dest/"final.pt",net)
    meta = dict(**signature(side,k),**m.size(net),file_bytes=(dest/"final.pt").stat().st_size,
                names=NAMES,history=history,trainable=sum(p.numel() for p in params),
                peak_MiB=torch.cuda.max_memory_allocated()//2**20,fit_seconds=time.monotonic()-start)
    validate(side,k,meta)
    b.save(dest/"frozen.json",meta)
    print("FROZEN",side,k,meta["parameters"],meta["real_scalars"],flush=True)


def tasks():
    rows = []
    for side in ("lora","wisig"):
        def add(stage,key,deps,files):
            name = stage+"-"+key
            rows.append((side+"-"+name,stage,[stage,side,key],[side+"-"+x for x in deps],
                         [ROOT/side/f for f in files]))
        add("prepare","source",[],["source.json"])
        for k in m.KEYS:
            add("fit",k,["prepare-source"],[k+"/frozen.json"])
            add("predict",k,["fit-"+k],[k+"/complete.json"])
            add("score",k,["predict-"+k],[k+"/paired.json"])
        add("score","pairs",["score-"+k for k in m.KEYS],["contrasts.json"])
    return rows


def occupied():
    return {gpu for pid,gpu in b.read(OLDER/"state.json")["running"].values() if gpu is not None}


if __name__=="__main__":
    if len(sys.argv)==1:
        dispatch(ROOT,tasks(),8,"sfx5_mobile_run.py","sfx5_mobile_run.py",occupied)
    else:
        policy()
        stage,side,k = sys.argv[1:]
        if side not in b.SIDES:
            raise ValueError("Unknown source")
        if stage=="score":
            from score_lcd6_shared import run
            run(side,k,ROOT,m.KEYS,controls=("SFX5",))
        else:
            if side=="wisig":
                import rx_run
                rx_run.bind()
            if stage=="prepare":
                prepare(side)
            elif stage=="fit":
                fit(side,k)
            elif stage=="predict":
                dest = ROOT/side/k
                validate(side,k,b.read(dest/"frozen.json"))
                net = load(dest/"final.pt",m.Mobile(k,b.N[side])).cuda().eval().requires_grad_(False)
                r.evaluate(side,k,dest,net,parent(side).cuda())
            else:
                raise ValueError("Invalid stage")
