"""From-scratch factorial study of transferable channel coefficients and frozen guidance."""
import sys
import time
import numpy as np
import torch
import band_repair_run as dev
import cross_equalizer as q
from band_repair_run import b, policy, export, load, size, direct, dispatch
from refine_run import training_bank
from many import extra_bank
from risk_field_run import load_order
from predict import decide

ROOT = b.RUNS/"20261224-phase1-iq-transfer-eq-wisig-lora-m8-r01"
SEED,NOISE = 2026122411,2026122412
EPOCHS,STEPS,SHARDS = 8,4800,10


def signature(side,k):
    if side not in b.SIDES or k not in q.KEYS:
        raise ValueError("Unknown equalizer")
    return dict(side=side,key=k,seed=SEED,noise_seed=NOISE,recipe=list(q.CONFIG[k]),
                parent_key="scratch",parent=None,packets=4800,channel_pairs=2400,
                observations_per_epoch=33600,epochs=EPOCHS,steps=STEPS,
                U_label_reads=0,target_reads=0,f_updated=False)


def restore(side,k):
    d = ROOT/side/k
    meta = b.read(d/"frozen.json")
    if (any(meta.get(t)!=v for t,v in signature(side,k).items())
            or meta["file_bytes"]!=(d/"final.pt").stat().st_size):
        raise ValueError("Unexpected fit or model file")
    net = load(d/"final.pt",q.Recovery(k,b.N[side])).eval().requires_grad_(False)
    if any(meta[field]!=v for field,v in size(net).items()):
        raise ValueError("Wrong equalizer parameter count")
    return net


def paired_rows(rx,mates,levels,nl,shards=SHARDS):
    rows = np.arange(len(rx))
    good = (rows>=nl)&(rows<mates)
    rng = np.random.default_rng(SEED)
    chosen = np.stack([rng.choice(np.flatnonzero(good&(rx==g)),48*shards,replace=False)
                       for g in np.unique(rx)])
    index = chosen.reshape(5,shards,48).transpose(1,0,2).reshape(shards,240)
    both = np.stack((index,mates[index]),axis=1)
    if (both.min()<nl or np.unique(both).size!=480*shards
            or not np.array_equal(mates[both[:,1]],both[:,0])
            or not np.array_equal(rx[both[:,0]],rx[both[:,1]])
            or not np.array_equal(levels[both[:,0]],levels[both[:,1]])):
        raise ValueError("Broken U channel pairing")
    return both


def cache(side,*,folder=ROOT,shards=SHARDS):
    root = b.source_parent(side)
    base = training_bank(side,root)
    more = extra_bank(side,len(base))
    mates = np.load(root/"mate.npy",allow_pickle=False)
    nl = b.ROLES[side][0]
    groups,levels = load_order(side,root,mates,nl)
    for j,idx in enumerate(paired_rows(groups,mates,levels,nl,shards)):
        # The original simulator key is the smaller pair ID plus slot and kind.
        # Slots 0,1,2 rotate elevation and each carry a suburban and urban draw.
        ids = idx.flatten()
        first = base[ids]
        extra = more[ids,:2].reshape(480,4,2,b.N[side])
        y = np.concatenate((first[:,[1,3]],extra[:,:,0]),1)
        s = np.concatenate((first[:,[2,4]],extra[:,:,1]),1)
        noise = np.sqrt(np.mean(np.abs(y-s)**2,axis=-1,keepdims=True))
        if noise.min()<=0 or not np.isfinite(noise).all() or not np.isfinite(first[:,0]).all():
            raise ValueError("Invalid native source bank")
        def iq(a):
            return torch.frombuffer(bytearray(a.tobytes()),dtype=torch.complex64).reshape(a.shape)
        data = dict(side=side,shard=j,ids=idx.tolist(),x=iq(first[:,0]),signal=iq(s),
                    sigma=torch.frombuffer(bytearray(noise.astype(np.float32).tobytes()),
                                           dtype=torch.float32).reshape(480,6,1))
        with (folder/side/("block"+str(j)+".pt")).open("xb") as f:
            torch.save(data,f)
        print("PAIRED",side,j,len(ids),flush=True)


def batches(side,j,rng,noise_rng,*,folder=ROOT):
    path = folder/side/("block"+str(j)+".pt")
    data = torch.load(str(path),map_location="cpu",mmap=True,weights_only=True)
    if data["side"]!=side or data["shard"]!=j or data["signal"].shape!=(480,6,b.N[side]):
        raise ValueError("Unexpected U shard")
    x,s,level = [data[k].cuda() for k in ("x","signal","sigma")]
    slots = torch.randperm(1440,generator=rng).reshape(60,24)
    clean = torch.randperm(240,generator=rng).reshape(60,4)
    for a,c in zip(slots,clean,strict=True):
        rows = torch.cat((a//6,a//6+240))
        slot = (a%6).repeat(2)
        sig = s[rows,slot]
        # Independent circular noise for the two signals under the same channel.
        eps = torch.randn(sig.shape,dtype=sig.dtype,device=sig.device,generator=noise_rng)
        obs = sig+level[rows,slot]*eps
        controls = x[torch.cat((c,c+240))]
        def add_controls(t):
            v,w = t.chunk(2)
            return torch.cat((v,controls[:4],w,controls[4:]))
        kind = torch.tensor(([2 if side=="wisig" else 1]*24+[0]*4)*2,
                            device=sig.device,dtype=torch.long)
        yield add_controls(obs),add_controls(sig),add_controls(x[rows]),kind


@torch.no_grad()
def held(side,net,ref,exact):
    ids = b.held_ids(side)
    if len(ids)!=300 or len(np.unique(ids))!=300:
        raise ValueError("Unexpected independent diagnostic set")
    x = b.tensor(b.roles(side,"U_s")[0][ids])
    x = x/q.rms(x)
    report = {}
    for v in b.VIEWS:
        if v=="clean":
            y = s = x
        else:
            a = np.load(b.source_parent(side)/"R0"/(v+".npy"),mmap_mode="r",allow_pickle=False)
            y,s = b.tensor(a[:,0]),b.tensor(a[:,1])
        if y.shape!=s.shape or y.shape!=x.shape:
            raise ValueError("Incomplete held observation")
        rows = []
        for obs,signal,clean in zip(y.split(24),s.split(24),x.split(24),strict=True):
            target = decide(ref,exact(clean),side)
            result,denoised,op = net.recover(obs)
            before = decide(ref,exact(obs),side)==target
            after = decide(ref,exact(result),side)==target
            kind = 0 if v=="clean" else (2 if side=="wisig" else 1)
            anchored = q.advance(signal) if kind==2 else signal
            errors = [q.distance(w,clean,anchored) for w in (obs,result)]
            noise = [((w-signal)/q.rms(obs)).abs().square().mean(1) for w in (obs,denoised)]
            rows.append(torch.stack((before,after,after&~before,before&~after,op[0].argmax(1)==kind,
                                     *errors,*noise,(q.rms(result-obs)/q.rms(obs)).flatten()),1))
        t = torch.cat(rows)
        if not t.isfinite().all():
            raise FloatingPointError("Invalid source diagnostic")
        report[v] = dict(n=300,raw=int(t[:,0].sum()),new=int(t[:,1].sum()),
            gain=int(t[:,2].sum()),harm=int(t[:,3].sum()),timing=int(t[:,4].sum()),
            raw_error=float(t[:,5].mean()),new_error=float(t[:,6].mean()),
            raw_noise=float(t[:,7].mean()),new_noise=float(t[:,8].mean()),change=float(t[:,9].mean()))
        print("HELD",v,report[v],flush=True)
    return report


def fit(side,k,smoke=False,*,recipe=q,root=ROOT,metadata=signature,build=None):
    start = time.monotonic()
    torch.manual_seed(SEED)
    rng = torch.Generator().manual_seed(SEED)
    noise_rng = torch.Generator(device="cuda").manual_seed(NOISE)
    net = (build(side,k) if build is not None else recipe.Recovery(k,b.N[side])).cuda()
    reader = None
    if net.guided:
        ref,exact,transform,guard = direct.bank.first.frozen_reader(side)
        def reader(t):
            return b.forward(ref,transform(t),side)
    opt = torch.optim.AdamW(net.parameters(),lr=.0005,weight_decay=.001,fused=True)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.00001)
    history,steps = [],0
    for epoch in range(EPOCHS):
        total = torch.zeros(len(recipe.FIELDS),device="cuda")
        for j in torch.randperm(SHARDS,generator=rng).tolist():
            for data in batches(side,j,rng,noise_rng):
                opt.zero_grad(set_to_none=True)
                loss,record = recipe.objective(net,*data,reader,1. if smoke else (steps+1)/STEPS)
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                if not record.isfinite().all() or (smoke and norm<=0):
                    raise FloatingPointError("Nonfinite recovery objective")
                opt.step()
                schedule.step()
                total += torch.cat((record,norm.view(1)))
                steps += 1
                if steps in (1,10) or steps%150==0:
                    print("FIT",side,k,steps,float(loss.detach()),round(time.monotonic()-start,2),flush=True)
                if smoke:
                    if net.guided:
                        guard.end_reader(ref)
                    with torch.no_grad():
                        sample = data[0][:4]
                        net.eval()
                        torch.testing.assert_close(net(sample)[:1],net(sample[:1]),rtol=.001,atol=.001)
                        if not torch.equal(q.switch_pairs(data[-1]),data[-1]):
                            raise ValueError("Mismatched timing classes")
                    print("REAL_CHECKPOINT_NO_QUERY_PASS",side,k,flush=True)
                    return
        history.append((total/600).tolist())
    if steps!=STEPS:
        raise ValueError("Incomplete fit")
    elapsed = time.monotonic()-start
    net.eval().requires_grad_(False)
    if not net.guided:
        ref,exact,_,guard = direct.bank.first.frozen_reader(side)
    diagnostics = held(side,net,ref,exact)
    guard.end_reader(ref)
    d = root/side/k
    d.mkdir()
    net.cpu()
    export(d/"final.pt",net)
    b.save(d/"frozen.json",dict(**metadata(side,k),**size(net),fit_seconds=elapsed,
            file_bytes=(d/"final.pt").stat().st_size,peak_MiB=torch.cuda.max_memory_reserved()//2**20,
            history=history,names=list(recipe.FIELDS),trainable=sum(p.numel() for p in net.parameters())))
    b.save(d/"held.json",diagnostics)
    print("FROZEN",side,k,flush=True)


def tasks():
    jobs = []
    for side in ("lora","wisig"):
        jobs.append((side+"-prepare-source","prepare",["prepare",side,"source"],[],
                     [ROOT/side/"source.json"]))
        for g in (3,2,1,0):
            k = q.KEYS[g]
            d = ROOT/side/k
            jobs.append((side+"-fit-"+k,"fit",["fit",side,k],[side+"-prepare-source"],[d/"frozen.json"]))
            jobs.append((side+"-predict-"+k,"predict",["predict",side,k],[side+"-fit-"+k],[d/"complete.json"]))
            jobs.append((side+"-score-"+k,"score",["score",side,k],[side+"-predict-"+k],[d/"paired.json"]))
    return jobs


def required(stage,side):
    return 7200 if side=="lora" else 4200


if __name__=="__main__":
    if len(sys.argv)==1:
        dispatch(ROOT,tasks(),8,"cross_equalizer_run.py","cross_equalizer_run.py",set,dev.Capacity(required))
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
                cache(side)
                for k in (q.KEYS[3],q.KEYS[0]):
                    fit(side,k,True)
                b.save(ROOT/side/"source.json",dict(side=side,packets=4800,pairs=2400,target_reads=0,
                       U_label_reads=0,reserved_MiB=torch.cuda.max_memory_reserved()//2**20))
            elif mode=="fit":
                fit(side,key)
            else:
                direct.predict(side,q.KEYS.index(key),root=ROOT,recipe=q,loader=restore)
