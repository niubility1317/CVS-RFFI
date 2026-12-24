"""Disentangle across-packet similarities and within-packet scene invariance."""
import sys
import time
import torch

import packet_memory_run as prior
import relational_wave as q
from packet_memory_run import b, dev, direct, policy, export, load, size, dispatch, held

ROOT = b.RUNS/"20261224-phase1-iq-relational-wave-wisig-lora-m8-r01"
SEED,NOISE = 2026122415,2026122416
SHARDS,STEPS = 40,2400


def signature(side,k):
    if side not in b.SIDES or k not in q.KEYS:
        raise ValueError("Wrong dataset or similarity objective")
    return dict(side=side,key=k,parent_key=q.PARENT,parent=str(dev.BASES[q.PARENT]/side/q.PARENT/"final.pt"),
                seed=SEED,noise_seed=NOISE,subset_seed=prior.bank.SEED,recipe=list(q.CONFIG[k]),
                packets=19200,channel_pairs=9600,scene_pairs=57600,epochs=1,observations_per_epoch=134400,
                training_source=str(prior.ROOT/side),steps=STEPS,upstream_steps=4800,
                U_label_reads=0,target_reads=0,f_updated=False)


def restore(side,k):
    d = ROOT/side/k
    meta = b.read(d/"frozen.json")
    if (any(meta.get(t)!=v for t,v in signature(side,k).items())
            or meta["file_bytes"]!=(d/"final.pt").stat().st_size):
        raise ValueError("Wrong parent or source fit")
    model = q.Recovery(k,b.N[side],dev.gain.q.EditBalance(q.PARENT,b.N[side]))
    net = load(d/"final.pt",model).eval().requires_grad_(False)
    if any(meta[field]!=v for field,v in size(net).items()):
        raise ValueError("Wrong deployment size")
    return net


def indices(rng):
    slots = torch.rand(480,6,generator=rng).argsort(1)
    clean = torch.randperm(480,generator=rng).reshape(60,8)
    for i in range(3):
        for j,rows in enumerate(torch.randperm(480,generator=rng).reshape(20,24)):
            yield rows,slots[rows,2*i],slots[rows,2*i+1],clean[i*20+j]


def batches(side,j,rng,noise):
    path = prior.ROOT/side/("block"+str(j)+".pt")
    data = torch.load(str(path),map_location="cpu",mmap=True,weights_only=True)
    if (data["side"]!=side or data["shard"]!=j or data["signal"].shape!=(480,6,b.N[side])
            or data["x"].shape!=(480,b.N[side]) or data["sigma"].shape!=(480,6,1)):
        raise ValueError("Invalid paired source shard")
    x,s,level = [data[k].cuda() for k in ("x","signal","sigma")]
    kind = torch.tensor([2 if side=="wisig" else 1]*48+[0]*8,device="cuda",dtype=torch.long)
    for rows,a,c,clean in indices(rng):
        r = rows.repeat(2)
        ix = torch.cat((a,c))
        sig = s[r,ix]
        eps = torch.randn(sig.shape,dtype=sig.dtype,device=sig.device,generator=noise)
        y = sig+level[r,ix]*eps
        control = x[clean]
        obs,target,ground = (torch.cat((v,control)) for v in (y,sig,x[r]))
        yield obs,target,ground,kind


def fit(side,k,smoke=False):
    start = time.monotonic()
    torch.manual_seed(SEED)
    rng = torch.Generator().manual_seed(SEED)
    noise = torch.Generator(device="cuda").manual_seed(NOISE)
    parent = dev.backbone(side,q.PARENT)
    net = q.Recovery(k,b.N[side],parent).cuda().eval()
    ref,exact,transform,guard = direct.bank.first.frozen_reader(side)
    def reader(t):
        return b.forward(ref,transform(t),side)
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params,lr=.0004,weight_decay=.001,fused=True)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.00001)
    steps,history = 0,[]
    for j in torch.randperm(SHARDS,generator=rng).tolist():
        totals = torch.zeros(len(q.FIELDS),device="cuda")
        for y,s,x,kind in batches(side,j,rng,noise):
            if smoke:
                if not torch.equal(x[:24],x[24:48]) or not torch.equal(x[-8:],y[-8:]):
                    raise ValueError("Wrong within-packet pairs or controls")
                with torch.no_grad():
                    torch.testing.assert_close(net(y[:4]),parent(y[:4]))
            opt.zero_grad(set_to_none=True)
            loss,record = q.objective(net,y,s,x,kind,reader)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            if not record.isfinite().all() or (smoke and norm<=0):
                raise FloatingPointError("Invalid waveform fit")
            opt.step()
            schedule.step()
            steps += 1
            totals += torch.cat((record,norm.view(1)))
            if steps in (1,10) or steps%100==0:
                print("FIT",side,k,steps,float(loss.detach()),round(time.monotonic()-start,2),flush=True)
            if smoke:
                with torch.no_grad():
                    torch.testing.assert_close(net(y[:4])[:1],net(y[:1]),rtol=.001,atol=.001)
                    if net.output[-1].weight.abs().max()==0 or any(p.grad is not None for p in parent.parameters()):
                        raise ValueError("Invalid update scope")
                guard.end_reader(ref)
                print("REAL_CHECKPOINT_NO_QUERY_PASS",side,k,size(net),flush=True)
                return
        history.append((totals/60).tolist())
    if steps!=STEPS:
        raise ValueError("Incomplete fit")
    elapsed = time.monotonic()-start
    diagnostics = held(side,net.eval().requires_grad_(False),parent,ref,exact)
    guard.end_reader(ref)
    d = ROOT/side/k
    d.mkdir()
    net.cpu()
    export(d/"final.pt",net)
    b.save(d/"frozen.json",dict(**signature(side,k),**size(net),fit_seconds=elapsed,
           trainable=sum(p.numel() for p in params),history=history,names=list(q.FIELDS),
           file_bytes=(d/"final.pt").stat().st_size,peak_MiB=torch.cuda.max_memory_reserved()//2**20))
    b.save(d/"held.json",diagnostics)
    print("FROZEN",side,k,flush=True)


def prepare(side):
    folder = prior.ROOT/side
    src = b.read(folder/"source.json")
    if (src["side"]!=side or src["packets"]!=19200 or src["pairs"]!=9600
            or src["target_reads"] or src["U_label_reads"]):
        raise ValueError("Wrong PMR source packet bank")
    ids = []
    for j in range(SHARDS):
        item = torch.load(str(folder/("block"+str(j)+".pt")),map_location="cpu",mmap=True,weights_only=True)
        if item["side"]!=side or item["shard"]!=j:
            raise ValueError("Wrong side or ordering")
        ids.extend(item["ids"][0]+item["ids"][1])
    if len(ids)!=19200 or len(set(ids))!=19200 or min(ids)<b.ROLES[side][0] or max(ids)>=sum(b.ROLES[side])-300:
        raise ValueError("Training set must contain distinct native fitting U only")
    fit(side,"RLM3",True)
    b.save(ROOT/side/"source.json",dict(side=side,packets=19200,pairs=9600,source=str(folder),
           target_reads=0,U_label_reads=0,reserved_MiB=torch.cuda.max_memory_reserved()//2**20))


def tasks():
    jobs = []
    for side in ("lora","wisig"):
        jobs.append((side+"-prepare-source","prepare",["prepare",side,"source"],[],[ROOT/side/"source.json"]))
        for k in reversed(q.KEYS):
            d = ROOT/side/k
            jobs.append((side+"-fit-"+k,"fit",["fit",side,k],[side+"-prepare-source"],[d/"frozen.json"]))
            jobs.append((side+"-predict-"+k,"predict",["predict",side,k],[side+"-fit-"+k],[d/"complete.json"]))
            jobs.append((side+"-score-"+k,"score",["score",side,k],[side+"-predict-"+k],[d/"paired.json"]))
    return jobs


def required(stage,side):
    if side=="wisig":
        return 4600
    if stage=="prepare":
        return 8800
    if stage=="predict":
        return 6400
    peak = b.read(ROOT/side/"source.json")["reserved_MiB"]
    return max(7650,int(peak*1.08)+1250)


if __name__=="__main__":
    if len(sys.argv)==1:
        dispatch(ROOT,tasks(),8,"relational_wave_run.py","relational_wave_run.py",set,dev.Capacity(required))
    else:
        policy()
        mode,side,key = sys.argv[1:]
        if [mode,side,key] not in [job[2] for job in tasks()]:
            raise ValueError("Unknown task")
        if mode=="score":
            dev.score_one(side,key,folder=ROOT,keys=q.KEYS)
        else:
            if side=="wisig":
                import rx_run
                rx_run.bind()
            if mode=="prepare":
                prepare(side)
            elif mode=="fit":
                fit(side,key)
            else:
                direct.predict(side,q.KEYS.index(key),root=ROOT,recipe=q,loader=restore)
