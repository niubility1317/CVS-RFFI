"""Train a single noise estimator per side using the original R148 simulator draws."""
import os
import sys
import time
import numpy as np
import torch

import direct_paired_run as original
import band_repair_run as dev
from band_repair_run import b, policy, export, load, size, direct, dispatch, large
from predict import decide

STUDY = os.environ.get("FRONT_STUDY","PNF")
CONTROL = b.RUNS/"20261224-phase1-iq-pairedfront-wisig-lora-m4-r01"
if STUDY=="PNF":
    import paired_front as q
    ROOT = CONTROL
elif STUDY=="BVC":
    import bias_front as q
    ROOT = b.RUNS/"20261224-phase1-iq-biasfront-wisig-lora-m4-r01"
else:
    raise ValueError("Unknown front study")
SEED, STEPS = 2026122402,7200


def signature(side,k):
    if k not in q.KEYS:
        raise ValueError("Wrong noise objective")
    return dict(side=side,key=k,recipe=[q.CONFIG[k]],parent_key=q.PARENT,
                parent=str(large.ROOT/side/q.PARENT/"final.pt"),seed=SEED,
                packets=4800,signals=86400,source_observations=374400,noise_pairs=172800,
                target_reads=0,U_label_reads=0,f_updated=False,steps=STEPS,
                new_steps=STEPS if k==q.KEYS[-1] else 0)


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


def source(side,j,ids):
    i = j%8
    blocks = original.cache(side,i,ids[i])
    selected = [blocks[original.schedule(True,e,i)[0]] for e in (2*(j//8),2*(j//8)+1)]
    packets = torch.cat([a["ids"][:,0].reshape(150,18)[:,0] for a in selected])
    if not torch.equal(packets,direct.bank.packet_ids(j,ids)):
        raise ValueError("Mismatched R148 physical order")
    signals,levels = [],[]
    for item in selected:
        signal = item["s"]
        if signal.shape!=(2700,b.N[side]):
            raise ValueError("Wrong native noise reference")
        # The two R148 draws share the pre-noise channel output. Estimate their
        # common variance without constructing any identity or target quantity.
        observed = item["raw"][0][0]
        var = torch.stack([(a-signal).abs().square().mean(-1,True) for a in observed]).mean(0)
        levels.append(var.sqrt())
        signals.append(signal)
    profile = torch.cat(levels).cuda()
    if not torch.isfinite(profile).all() or profile.min()<=0:
        raise ValueError("Invalid measured noise level")
    return torch.cat(signals).cuda(),profile,torch.cat([a["x"] for a in selected]).cuda()


def batches(source_data,rng,noise_rng):
    signal,sigma,clean = source_data
    indices = torch.randperm(5400,generator=rng).reshape(225,24)
    plain = torch.cat([torch.randperm(300,generator=rng) for _ in range(3)]).reshape(225,4)
    for ix,t in zip(indices,plain,strict=True):
        s = signal[ix].repeat(2,1)
        level = sigma[ix].repeat(2,1)
        a = clean[t]
        eps = torch.randn(s.shape,device=s.device,dtype=s.dtype,generator=noise_rng)
        yield torch.cat((s+level*eps,a)),torch.cat((s,a)),torch.cat((level,level.new_zeros(4,1)))


@torch.no_grad()
def held(side,net):
    ref,exact,_,guard = direct.bank.first.frozen_reader(side)
    ids = b.held_ids(side)
    if len(ids)!=300 or len(np.unique(ids))!=300:
        raise ValueError("Wrong held source IDs")
    x = b.tensor(b.roles(side,"U_s")[0][ids])
    x = x/q.rms(x)
    report = {}
    if STUDY=="BVC":
        control = q.previous(CONTROL,side,b.N[side]).cuda()
        generator = torch.Generator(device="cuda").manual_seed(SEED+7)
    for view in b.VIEWS:
        if view=="clean":
            y = signal = x
        else:
            obs = np.load(b.source_parent(side)/"R0"/(view+".npy"),mmap_mode="r",allow_pickle=False)
            y,signal = b.tensor(obs[:,0]),b.tensor(obs[:,1])
        if y.shape!=signal.shape or y.shape!=x.shape:
            raise ValueError("Bad held observations")
        items,detail = [],[]
        for a,s,clean in zip(y.split(20),signal.split(20),x.split(20),strict=True):
            label = decide(ref,exact(clean),side)
            denoised = a-net.cleaner(a)[0]
            hits = [(decide(ref,exact(net.backbone(t)),side)==label).float()
                    for t in (a,denoised,s)]
            errors = [((t-s)/q.rms(s)).abs().square().mean(-1) for t in (a,denoised)]
            items.append(torch.stack((*hits,*errors),1))
            if STUDY=="BVC" and view!="clean":
                detail.append(q.diagnose(net,control,a,s,label,generator,
                              lambda t:decide(ref,exact(t),side)))
        values = torch.cat(items)
        if not values.isfinite().all():
            raise FloatingPointError("Invalid noise measurement")
        report[view] = dict(n=300,parent_agree=int(values[:,0].sum()),new_agree=int(values[:,1].sum()),
            noiseless_agree=int(values[:,2].sum()),parent_error=float(values[:,3].mean()),
            new_error=float(values[:,4].mean()))
        if detail:
            report[view]["diagnostic"] = q.summary(torch.cat(detail))
        print("HELD",view,report[view],flush=True)
    guard.end_reader(ref)
    return report


def fit(side,smoke=False):
    start = time.monotonic()
    ids = direct.physical(side)
    parent = dev.backbone(side,q.PARENT)
    torch.manual_seed(SEED)
    rng = torch.Generator().manual_seed(SEED)
    noise_rng = torch.Generator(device="cuda").manual_seed(SEED+1)
    net = q.Recovery(q.KEYS[-1],parent,b.N[side]).cuda()
    net.backbone.eval().requires_grad_(False)
    opt = torch.optim.AdamW(net.cleaner.parameters(),lr=.0005,weight_decay=.001,fused=True)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.00001)
    history,steps = [],0
    for epoch in range(2):
        total = torch.zeros(len(q.FIELDS),device="cuda")
        for j in torch.randperm(16,generator=rng).tolist():
            records = source(side,j,ids)
            for data in batches(records,rng,noise_rng):
                opt.zero_grad(set_to_none=True)
                loss,record = q.objective(net.cleaner,*data)
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(net.cleaner.parameters(),1.,error_if_nonfinite=True)
                if not record.isfinite().all() or (smoke and norm<=0):
                    raise FloatingPointError("Invalid noise estimator")
                opt.step()
                schedule.step()
                total += torch.cat((record,norm.view(1)))
                steps += 1
                if steps in (1,10) or steps%150==0:
                    print("FIT",side,steps,float(loss.detach()),round(time.monotonic()-start,2),flush=True)
                if smoke:
                    with torch.no_grad():
                        y,s,level = data
                        if (not torch.equal(s[:24],s[24:48]) or torch.equal(y[:24],y[24:48])
                                or not torch.equal(y[-4:],s[-4:]) or level[-4:].any()):
                            raise ValueError("Corrupt pair assignment")
                        net.eval()
                        check = net(y[:3])
                        torch.testing.assert_close(check[:1],net(y[:1]),rtol=.001,atol=.001)
                        if any(p.grad is not None for p in parent.parameters()):
                            raise ValueError("Backbone gradient")
                    b.save(ROOT/side/"source.json",dict(side=side,parent=q.PARENT,target_reads=0,
                           U_label_reads=0,reserved_MiB=torch.cuda.max_memory_reserved()//2**20))
                    print("REAL_CHECKPOINT_NO_QUERY_PASS",side,flush=True)
                    return
            del records
        history.append((total/3600).tolist())
    if steps!=STEPS or any(p.grad is not None for p in net.backbone.parameters()):
        raise ValueError("Unexpected budget or backbone gradient")
    elapsed = time.monotonic()-start
    net.eval().requires_grad_(False)
    diagnostics = held(side,net)
    net.cpu()
    for k in q.KEYS:
        d = ROOT/side/k
        d.mkdir()
        export(d/"final.pt",net)
        b.save(d/"frozen.json",dict(**signature(side,k),**size(net),fit_seconds=elapsed,
               file_bytes=(d/"final.pt").stat().st_size,peak_MiB=torch.cuda.max_memory_reserved()//2**20,
               history=history,names=list(q.FIELDS),trainable=sum(p.numel() for p in net.cleaner.parameters()),
               source_diagnostic_key=q.KEYS[-1]))
        b.save(d/"held.json",diagnostics)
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
    return 7000 if side=="lora" else 3900


if __name__=="__main__":
    if len(sys.argv)==1:
        dispatch(ROOT,tasks(),2*len(q.KEYS),"paired_front_run.py","paired_front_run.py",set,dev.Capacity(required))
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
