"""Three nested reductions vs. a direct cut, with matched source updates and scoring."""
import sys
import time
import copy
import subprocess

import torch
from torch import nn

import bindings as b
import lcd6_shared_run as r
import sfx5_mobile_run as data
import sfx5_observation_run as initial
import sfx5_progressive as p
from sfx5_mobile import size
from fit import export,load,policy
from frozen_guide_run import FrozenStudy
from lcd6_shared_dispatch import dispatch

ROOT = b.RUNS / "20261221-phase1-sfx5-progressive-prune-wisig-lora-m18-r01"
SEED = 2026122188
WIDTH = (719793,619185,486873)
NAMES = ("loss","previous","anchor","original","hidden","risk","injury","gradient")


def origin(side):
    return initial.ROOT/side/"OMD2"


def signature(side,key):
    if side not in b.SIDES or key not in p.KEYS:
        raise ValueError("Unexpected student")
    previous,depth,guide,sections = p.CONFIG[key]
    source = origin(side) if previous=="OMD2" else ROOT/side/previous
    return dict(side=side,key=key,parent=str(source/"final.pt"),depth=depth,guide=guide,
                seed=SEED,steps=len(sections)*200,total_steps=(sections[-1]+1)*200 if sections else 0,
                sections=list(sections),target_reads=0,U_label_reads=0,f_updated=False)


def validate(side,key,meta):
    expected = signature(side,key)
    if (any(meta.get(k)!=v for k,v in expected.items()) or
            meta["parameters"]!=WIDTH[expected["depth"]-1] or meta["real_scalars"]>=1000000):
        raise ValueError("Incompatible pruning trajectory")


def restore(side,key):
    if key=="OMD2":
        path = origin(side)
        initial.validate(side,key,b.read(path/"frozen.json"))
        model = initial.o.Observer(key)
    else:
        path = ROOT/side/key
        validate(side,key,b.read(path/"frozen.json"))
        model = p.skeleton(key)
    return load(path/"final.pt",model).eval().requires_grad_(False)


def groups(section):
    # Same order and same disjoint sections for direct and staged reductions.
    g = torch.Generator().manual_seed(SEED)
    for j in torch.randperm(8,generator=g).tolist():
        yield j,list(data.batches(g))[25*section:25*(section+1)]


def microbatches(ix,clean):
    for i in range(4):
        pos = torch.arange(6)+6*i
        idx = torch.cat((pos,pos+24,torch.tensor([48+i])))
        yield ix[idx],clean[idx]


def compact(side,teacher,depth,ids):
    q = data.bank(side,0,ids)
    gen = torch.Generator().manual_seed(SEED)
    signals = (q["data"]["y"][ix].cuda() for ix,_ in list(data.batches(gen))[:4])
    gram = p.moments(teacher,depth,signals)
    return p.reduce(copy.deepcopy(teacher).cpu(),depth,gram).cuda()


def update(net,teacher,side,reader,transform,opt,params,q,ix,clean):
    opt.zero_grad(set_to_none=True)
    sums = torch.zeros(len(NAMES)-1,device="cuda")
    for index,packets in microbatches(ix,clean):
        y = q["data"]["y"][index].cuda()
        x = q["x"][packets].cuda()
        final = q["data"]["final"][index].cuda()
        loss,log = p.objective(net,teacher,side,reader,transform,y,x,final)
        (loss/4).backward()
        sums += log/4
    norm = nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
    if not sums.isfinite().all():
        raise FloatingPointError("Nonfinite objective")
    opt.step()
    return torch.cat((sums,norm.view(1)))


def prepare(side):
    teacher = restore(side,"OMD2").cuda()
    ids = r.bank.ids_for(side)
    q = data.bank(side,0,ids)
    student = compact(side,teacher,3,ids)
    reader,exact,transform = b.get_reader(side)
    guard = FrozenStudy("FG04")
    guard.begin_reader(reader)
    ix,clean = next(data.batches(torch.Generator().manual_seed(SEED)))
    params = p.trainable(student)
    log = update(student,teacher,side,reader,transform,
                 torch.optim.AdamW(params,lr=.00005,fused=True),params,q,ix,clean)
    with torch.no_grad():
        y = q["data"]["y"][ix[:4]].cuda()
        z = student(y)
        torch.testing.assert_close(z[:1],student(y[:1]),atol=.001,rtol=.001)
        r.decide(reader,exact(z),side)
    if log[-1]<=0 or any(t.grad is not None for t in teacher.parameters()):
        raise ValueError("Invalid inherited gradient")
    guard.end_reader(reader)
    print("REAL_CHECKPOINT_NO_QUERY_PASS",side,log.tolist(),flush=True)
    b.save(ROOT/side/"source.json",dict(teacher=str(origin(side)),cache=str(data.ROOT/side),
           reserved_MiB=torch.cuda.max_memory_reserved()//2**20,target_reads=0,U_label_reads=0))


def fit(side,key):
    start = time.monotonic()
    previous,depth,guide,sections = p.CONFIG[key]
    torch.manual_seed(SEED)
    teacher = restore(side,previous).cuda()
    ids = r.bank.ids_for(side)
    net = compact(side,teacher,depth,ids)
    reader = transform = None
    if guide:
        reader,_,transform = b.get_reader(side)
        guard = FrozenStudy("FG04")
        guard.begin_reader(reader)
    steps,history = 0,[]
    params = p.trainable(net) if sections else []
    for section in sections:
        opt = torch.optim.AdamW(params,lr=.000075,weight_decay=.001,fused=True)
        clock = torch.optim.lr_scheduler.CosineAnnealingLR(opt,200,eta_min=.00001)
        sums = torch.zeros(len(NAMES),device="cuda")
        for j,batches in groups(section):
            q = data.bank(side,j,ids)
            for ix,clean in batches:
                log = update(net,teacher,side,reader,transform,opt,params,q,ix,clean)
                sums += log
                clock.step()
                steps += 1
                if steps in (1,10) or steps%50==0:
                    print("FIT",side,key,steps,float(log[0]),round(time.monotonic()-start,1),flush=True)
            del q
        history.append((sums/200).tolist())
    if guide:
        guard.end_reader(reader)
    if steps!=200*len(sections):
        raise ValueError("Incomplete schedule")
    dest = ROOT/side/key
    dest.mkdir()
    net.eval().requires_grad_(False).cpu()
    export(dest/"final.pt",net)
    meta = dict(**signature(side,key),**size(net),file_bytes=(dest/"final.pt").stat().st_size,
                names=NAMES,history=history,trainable=sum(t.numel() for t in params),
                peak_MiB=torch.cuda.max_memory_allocated()//2**20,fit_seconds=time.monotonic()-start)
    validate(side,key,meta)
    b.save(dest/"frozen.json",meta)
    print("FROZEN",side,key,meta["parameters"],steps,flush=True)


def tasks():
    rows = []
    for side in ("lora","wisig"):
        def add(stage,k,deps,files):
            rows.append((side+"-"+stage+"-"+k,stage,[stage,side,k],[side+"-"+x for x in deps],
                         [ROOT/side/f for f in files]))
        add("prepare","source",[],["source.json"])
        for k in p.KEYS:
            parent = p.CONFIG[k][0]
            add("fit",k,["prepare-source" if parent=="OMD2" else "fit-"+parent],[k+"/frozen.json"])
            add("predict",k,["fit-"+k],[k+"/complete.json"])
            add("score",k,["predict-"+k],[k+"/paired.json"])
        add("score","pairs",["score-"+k for k in p.KEYS],["contrasts.json"])
    return rows


def required(stage,side):
    if stage=="prepare":
        return 8300 if side=="lora" else 3000
    if stage=="predict":
        return 3800 if side=="lora" else 2400
    actual = b.read(ROOT/side/"source.json")["reserved_MiB"]
    return max(3000 if side=="wisig" else 4800,int(1.15*actual)+900)


def gpu_choices(job,running):
    _,stage,(_,side,_),_,_ = job
    if stage=="prepare" and not (origin(side)/"frozen.json").is_file():
        return []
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
        dispatch(ROOT,tasks(),18,"sfx5_progressive_run.py","sfx5_progressive_run.py",set,gpu_choices)
    else:
        policy()
        stage,side,k = sys.argv[1:]
        if side not in b.SIDES:
            raise ValueError("Unexpected source")
        if stage=="score":
            from score_lcd6_shared import run
            run(side,k,ROOT,p.KEYS,controls=("SFX5",))
        else:
            if side=="wisig":
                import rx_run
                rx_run.bind()
            if stage=="prepare":
                prepare(side)
            elif stage=="fit":
                fit(side,k)
            elif stage=="predict":
                r.evaluate(side,k,ROOT/side/k,restore(side,k).cuda(),data.parent(side).cuda())
            else:
                raise ValueError("Invalid stage")
