"""Paired training and eight fixed-channel observations per held source packet."""
import sys
import time
import numpy as np
import torch
import repeat_risk as q
import band_repair_run as dev
import btl1_residual_run as bank
from band_repair_run import b, policy, export, load, size, direct, dispatch, large
from predict import decide
from cross_equalizer import advance, distance

ROOT = b.RUNS/"20261224-phase1-iq-repeat-risk-wisig-lora-m8-r01"
NOISE_SEED,DRAWS = 2026122418,8


def signature(side,k):
    if side not in b.SIDES or k not in q.KEYS:
        raise ValueError("Invalid paired regression")
    return dict(side=side,key=k,recipe=q.CONFIG[k],parent_key=q.PARENT,
                parent=str(large.ROOT/side/q.PARENT/"final.pt"),seed=2026122201,
                packets=4800,noise_pairs=28800,source_observations=62400,
                cached_stages=str(bank.ROOT/side),noise_seed=NOISE_SEED,diagnostic_draws=DRAWS,
                fitted_values=q.COUNT,new_steps=0,target_reads=0,U_label_reads=0,f_updated=False)


def restore(side,k):
    d = ROOT/side/k
    meta = b.read(d/"frozen.json")
    if (any(meta.get(t)!=v for t,v in signature(side,k).items())
            or meta["file_bytes"]!=(d/"final.pt").stat().st_size):
        raise ValueError("Wrong paired source or export")
    core = large.q.Factor(q.PARENT,b.N[side])
    model = load(d/"final.pt",q.Recovery(k,core,b.N[side])).eval().requires_grad_(False)
    if any(meta[t]!=v for t,v in size(model).items()):
        raise ValueError("Wrong model size")
    return model


def observations(item,reader,step):
    d = item["data"]
    out = []
    for start,end in ((0,3600),(3600,3900)):
        for ix in torch.arange(start,end).split(step):
            pack = ix-3600 if start else (ix%1800)//6
            stages = tuple(d[field][ix].cuda() for field in ("y","observation","tc","anchor","final"))
            out.append(q.design(q.describe(stages),item["clean"][pack].cuda(),reader,bool(start)))
    return torch.cat(out)


def matched_draws(y,signal,rng):
    if y.shape!=signal.shape or y.ndim!=2 or y.dtype!=torch.complex64:
        raise ValueError("Invalid received pair")
    noise = torch.randn((DRAWS-1,*y.shape),dtype=y.dtype,device=y.device,generator=rng)
    other = signal[None]+noise*(q.rms(y-signal)[None]/q.rms(noise))
    return torch.cat((y[None],other,signal[None]))


def hit_bits(prediction,ground):
    if prediction.shape!=(DRAWS+1,len(ground)):
        raise ValueError("Wrong number of noise repetitions")
    correct = prediction==ground[None]
    places = 2**torch.arange(DRAWS,device=ground.device)
    mask = (correct[:-1].T*places).sum(1)
    constant = (prediction[:DRAWS]==prediction[:1]).all(0)
    return torch.stack((mask,correct[-1].long(),constant.long()),1)


@torch.no_grad()
def held(side,parent,models,ref,exact):
    ids = b.held_ids(side)
    waves,groups,_ = b.roles(side,"U_s")
    labels,count = np.unique(groups[ids],return_counts=True)
    if len(np.unique(ids))!=300 or count.tolist()!=[60]*5:
        raise ValueError("Wrong held packet or receiver set")
    x = b.tensor(waves[ids])
    x = x/q.rms(x)
    step = 24 if side=="lora" else 128
    rng = torch.Generator(device="cuda").manual_seed(NOISE_SEED)
    def classify(t):
        return torch.cat([decide(ref,exact(u),side) for u in t.split(step)])
    target = classify(x)
    modes = (q.PARENT,*q.KEYS)
    records = {}
    for v in b.VIEWS:
        if v=="clean":
            obs = x[None]
            anchor = x
        else:
            pair = np.load(b.source_parent(side)/"R0"/(v+".npy"),mmap_mode="r",allow_pickle=False)
            y,s = b.tensor(pair[:,0]),b.tensor(pair[:,1])
            if y.shape!=x.shape:
                raise ValueError("Held signal order mismatch")
            obs = matched_draws(y,s,rng)
            anchor = advance(s) if side=="wisig" else s
        answers,errors,changes = [],[],[]
        order = torch.arange(len(x),device=x.device).repeat(len(obs))
        for u,ix in zip(obs.flatten(0,1).split(step),order.split(step),strict=True):
            data = q.describe(q.parts(parent,u))
            z = data[0]
            batch = [z]+[models[k].apply_edit(data) for k in q.KEYS]
            answers.append(classify(torch.cat(batch)).reshape(len(batch),len(u)))
            errors.append(torch.stack([distance(t,x[ix],anchor[ix]) for t in batch]))
            changes.append(torch.stack([(t-z).abs().square().mean(1).sqrt()/q.rms(z).flatten() for t in batch]))
        p,e,c = [torch.cat(t,1).reshape(len(modes),len(obs),len(x)) for t in (answers,errors,changes)]
        if not e.isfinite().all() or not c.isfinite().all():
            raise FloatingPointError("Invalid diagnostic")
        detail = {}
        for i,key in enumerate(modes):
            take = slice(None) if v=="clean" else slice(None,-1)
            detail[key] = dict(agree_observed=int((p[i,0]==target).sum()),
                mse=float(e[i,take].mean()),relative_change=float(c[i,take].mean()))
            if v!="clean":
                detail[key]["outcomes"] = hit_bits(p[i],target).tolist()
        records[v] = detail
        print("HELD",side,v,len(obs),detail[q.PARENT]["agree_observed"],flush=True)
    return dict(side=side,draws=DRAWS,seed=NOISE_SEED,rx=groups[ids].tolist(),
                reader=2026092702 if side=="lora" else 2026092701,views=records)


def fit(side,smoke=False):
    start = time.monotonic()
    ids = direct.physical(side)
    parent = dev.backbone(side,q.PARENT).cuda().eval().requires_grad_(False)
    ref,exact,transform,guard = direct.bank.first.frozen_reader(side)
    def reader(u):
        return b.forward(ref,transform(u),side)[0]
    grams = None
    chunks = 1 if smoke else 16
    for j in range(chunks):
        item = bank.source(side,j,ids)
        if smoke:
            with torch.no_grad():
                d = item["data"]
                sample = d["y"][:4].cuda()
                for actual,field in zip(q.parts(parent,sample),("y","observation","tc","anchor","final"),strict=True):
                    torch.testing.assert_close(actual,d[field][:4].cuda(),rtol=.002,atol=.002)
                torch.testing.assert_close(reader(d["y"][3600:3604].cuda()),
                        item["clean"][:4].cuda(),rtol=.002,atol=.002)
        g = q.moments(observations(item,reader,24 if side=="lora" else 128))
        grams = g if grams is None else grams+g
        print("SOURCE",side,j+1,3900,flush=True)
        del item,g
    weights = q.solve(grams,3900*chunks)
    models = {}
    for k in q.KEYS:
        models[k] = q.Recovery(k,parent,b.N[side]).cuda().eval()
        models[k].coeff.copy_(weights[k])
    elapsed = time.monotonic()-start
    if smoke:
        pred = q.grouped(models,sample)
        with torch.no_grad():
            for k,m in models.items():
                torch.testing.assert_close(m(sample[:1]),pred[k][:1],rtol=.001,atol=.001)
                if not m.coeff.abs().max()>0:
                    raise ValueError("Inactive noise decomposition")
                decide(ref,exact(pred[k]),side)
        guard.end_reader(ref)
        b.save(ROOT/side/"source.json",dict(side=side,cache=str(bank.ROOT/side),parent=q.PARENT,
               target_reads=0,U_label_reads=0,reserved_MiB=torch.cuda.max_memory_reserved()//2**20))
        print("REAL_CHECKPOINT_NO_QUERY_PASS",side,flush=True)
        return
    diagnostic = held(side,parent,models,ref,exact)
    guard.end_reader(ref)
    b.save(ROOT/side/"repeat.json",diagnostic)
    for k,net in models.items():
        d = ROOT/side/k
        d.mkdir()
        net.cpu()
        export(d/"final.pt",net)
        b.save(d/"frozen.json",dict(**signature(side,k),**size(net),fit_seconds=elapsed,
                file_bytes=(d/"final.pt").stat().st_size,peak_MiB=torch.cuda.max_memory_reserved()//2**20))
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
    return 7100 if side=="lora" else 3900


if __name__=="__main__":
    if len(sys.argv)==1:
        dispatch(ROOT,tasks(),2*len(q.KEYS),"repeat_risk_run.py","repeat_risk_run.py",set,dev.Capacity(required))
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
