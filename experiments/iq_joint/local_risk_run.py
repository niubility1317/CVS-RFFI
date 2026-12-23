"""Source-only local noise reliability, paired with an equal-energy control."""
import sys
import time
import numpy as np
import torch
import local_risk as q
import band_repair_run as dev
from band_repair_run import b, policy, export, load, size, direct, dispatch, large
from paired_front_run import source, batches, required
from predict import decide

ROOT = b.RUNS/"20261224-phase1-iq-localrisk-wisig-lora-m4-r01"
BVC = b.RUNS/"20261224-phase1-iq-biasfront-wisig-lora-m4-r01"
SEED, STEPS = 2026122404,7200


def signature(side,k):
    if k not in q.KEYS:
        raise ValueError("Wrong local correction")
    return dict(side=side,key=k,recipe=[q.CONFIG[k]],parent_key="BVC1",
                parent=str(BVC/side/"BVC1"/"final.pt"),seed=SEED,
                packets=4800,signals=86400,source_observations=374400,noise_pairs=172800,
                target_reads=0,U_label_reads=0,f_updated=False,steps=STEPS,
                new_steps=STEPS if k==q.KEYS[-1] else 0)


def initialize(side):
    import bias_front
    path = BVC/side/"BVC1"
    meta = b.read(path/"frozen.json")
    if (meta["key"]!="BVC1" or meta["side"]!=side or meta["steps"]!=7200 or
            meta["seed"]!=2026122402 or meta["recipe"]!=[1.] or meta["noise_pairs"]!=172800
            or meta["parent"]!=str(large.ROOT/side/q.PARENT/"final.pt") or
            meta["file_bytes"]!=(path/"final.pt").stat().st_size or
            any(meta[t] for t in ("f_updated","U_label_reads","target_reads"))):
        raise ValueError("Mismatched BVC1, BTL1 or noise data")
    original = bias_front.Recovery("BVC1",large.q.Factor("BTL1",b.N[side]),b.N[side])
    load(path/"final.pt",original).eval().requires_grad_(False)
    torch.manual_seed(SEED)
    net = q.Recovery(q.KEYS[1],original.backbone,b.N[side])
    net.cleaner = original.cleaner
    return net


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


@torch.no_grad()
def held(side,net):
    ref,exact,_,guard = direct.bank.first.frozen_reader(side)
    ids = b.held_ids(side)
    if len(ids)!=300 or len(np.unique(ids))!=300:
        raise ValueError("Wrong held source IDs")
    x = b.tensor(b.roles(side,"U_s")[0][ids])
    x = x/q.rms(x)
    report = {k:{} for k in q.KEYS}
    for view in b.VIEWS:
        if view=="clean":
            y = signal = x
        else:
            obs = np.load(b.source_parent(side)/"R0"/(view+".npy"),mmap_mode="r",allow_pickle=False)
            y,signal = b.tensor(obs[:,0]),b.tensor(obs[:,1])
        if y.shape!=signal.shape or y.shape!=x.shape:
            raise ValueError("Bad held observations")
        items = {k:[] for k in q.KEYS}
        for a,s,clean in zip(y.split(20),signal.split(20),x.split(20),strict=True):
            label = decide(ref,exact(clean),side)
            baseline = decide(ref,exact(net.backbone(a)),side)==label
            estimates = net.corrections(a)
            for k,mode in q.CONFIG.items():
                change = estimates[mode]
                denoised = a-change
                current = decide(ref,exact(net.backbone(denoised)),side)==label
                errors = [((t-s)/q.rms(s)).abs().square().mean(-1) for t in (a,denoised)]
                items[k].append(torch.stack((baseline.float(),current.float(),*errors,
                       (change.abs().square().mean(1).sqrt()/q.rms(a).flatten())),1))
        for k in q.KEYS:
            v = torch.cat(items[k])
            if not v.isfinite().all():
                raise FloatingPointError("Bad held diagnostic")
            report[k][view] = dict(n=300,parent_agree=int(v[:,0].sum()),new_agree=int(v[:,1].sum()),
                parent_error=float(v[:,2].mean()),new_error=float(v[:,3].mean()),
                removed_rms=float(v[:,4].mean()))
        torch.testing.assert_close(torch.cat(items[q.KEYS[0]])[:,4],torch.cat(items[q.KEYS[1]])[:,4],
                                   atol=1.e-6,rtol=1.e-5)
        print("HELD",view,report[net.key][view],flush=True)
    guard.end_reader(ref)
    return report


def fit(side,smoke=False):
    start = time.monotonic()
    ids = direct.physical(side)
    net = initialize(side).cuda()
    rng = torch.Generator().manual_seed(SEED)
    noise_rng = torch.Generator(device="cuda").manual_seed(SEED+1)
    opt = torch.optim.AdamW(net.risk.parameters(),lr=.0005,weight_decay=.001,fused=True)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.00001)
    history,steps = [],0
    for epoch in range(2):
        total = torch.zeros(len(q.FIELDS),device="cuda")
        for j in torch.randperm(16,generator=rng).tolist():
            records = source(side,j,ids)
            for y,s,level in batches(records,rng,noise_rng):
                opt.zero_grad(set_to_none=True)
                loss,record = q.objective(net,y,s)
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(net.risk.parameters(),1.,error_if_nonfinite=True)
                if not record.isfinite().all() or (smoke and norm<=0):
                    raise FloatingPointError("Invalid source projection")
                opt.step()
                schedule.step()
                total += torch.cat((record,norm.view(1)))
                steps += 1
                if steps in (1,10) or steps%150==0:
                    print("FIT",side,steps,float(loss.detach()),round(time.monotonic()-start,2),flush=True)
                if smoke:
                    with torch.no_grad():
                        net.eval()
                        sample = y[:4]
                        a,c = net.corrections(sample).values()
                        torch.testing.assert_close(q.rms(a),q.rms(c),rtol=.0001,atol=.0001)
                        torch.testing.assert_close(net(sample)[:1],net(sample[:1]),rtol=.001,atol=.001)
                        if any(p.grad is not None for m in (net.backbone,net.cleaner) for p in m.parameters()):
                            raise ValueError("Frozen parameters received gradients")
                    b.save(ROOT/side/"source.json",dict(side=side,parent="BVC1",target_reads=0,
                           U_label_reads=0,reserved_MiB=torch.cuda.max_memory_reserved()//2**20))
                    print("REAL_CHECKPOINT_NO_QUERY_PASS",side,flush=True)
                    return
            del records
        history.append((total/3600).tolist())
    if steps!=STEPS:
        raise ValueError("Unexpected budget")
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
               history=history,names=list(q.FIELDS),trainable=sum(p.numel() for p in net.risk.parameters()),
               source_diagnostic_key=k))
        b.save(d/"held.json",diagnostics[k])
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


if __name__=="__main__":
    if len(sys.argv)==1:
        dispatch(ROOT,tasks(),2*len(q.KEYS),"local_risk_run.py","local_risk_run.py",set,dev.Capacity(required))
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
