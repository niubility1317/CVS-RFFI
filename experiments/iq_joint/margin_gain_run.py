"""One pass over frozen BTL1 source cache; no target features or labels for fitting."""
import sys
import time
import torch
import margin_gain as q
import band_repair_run as dev
import btl1_residual_run as bank
from band_repair_run import b, policy, export, load, size, direct, dispatch, large

ROOT = b.RUNS/"20261224-phase1-iq-margin-wisig-lora-m16-r01"


def signature(side,k):
    return dict(side=side,key=k,recipe=list(q.CONFIG[k]),parent_key=q.PARENT,
                parent=str(large.ROOT/side/q.PARENT/"final.pt"),seed=2026122201,
                packets=4800,source_observations=62400,noise_pairs=28800,
                target_reads=0,U_label_reads=0,f_updated=False,new_steps=0)


def restore(side,k):
    path = ROOT/side/k
    meta = b.read(path/"frozen.json")
    if (any(meta.get(t)!=v for t,v in signature(side,k).items())
            or meta["file_bytes"]!=(path/"final.pt").stat().st_size):
        raise ValueError("Wrong side, fit, or checkpoint")
    core = large.q.Factor(q.PARENT,b.N[side])
    net = load(path/"final.pt",q.MarginGain(k,core,b.N[side])).eval().requires_grad_(False)
    if any(meta[t]!=v for t,v in size(net).items()):
        raise ValueError("Inconsistent deployment state")
    return net


def compute(side,ref,transform,item,*,smoke=False):
    d = item["data"]
    if any(len(d[t])!=3900 for t in ("observation","tc","anchor","final")) or len(item["clean"])!=300:
        raise ValueError("Incomplete source shard")
    def forward(z):
        return b.forward(ref,transform(z),side)[0]
    rows = []
    step = 24 if side=="lora" else 128
    for start,end in ((0,3600),(3600,3900)):
        for ix in torch.arange(start,end).split(step):
            fields = [d[k][ix].cuda() for k in ("observation","tc","anchor","final")]
            data = q.components(*fields)
            clean = item["clean"][ix-3600 if start else (ix%1800)//6].cuda()
            rows.append(q.observations(data,clean,forward,plain=bool(start)))
            if smoke:
                break
    obs = torch.cat(rows)
    if not obs.isfinite().all():
        raise FloatingPointError("Invalid source gradient")
    return obs


def run_fit(side,smoke):
    start = time.monotonic()
    ids = direct.physical(side)
    net = dev.backbone(side,q.PARENT)
    ref,_,transform,guard = direct.bank.first.frozen_reader(side)
    rows = []
    for j in range(1 if smoke else 16):
        item = bank.source(side,j,ids)
        if smoke:
            net.cuda()
            data = item["data"]
            sample = data["y"][:4].cuda()
            with torch.no_grad():
                result = q.parts(net,sample)
                torch.testing.assert_close(result[0],data["final"][:4].cuda(),rtol=.002,atol=.002)
                cached = q.components(*(data[t][:4].cuda() for t in ("observation","tc","anchor","final")))
                torch.testing.assert_close(cached[1],result[1],rtol=.002,atol=.002)
                trial = q.MarginGain(q.KEYS[-1],net,b.N[side]).eval().cuda()
                torch.testing.assert_close(trial(sample),net(sample))
        rows.append(compute(side,ref,transform,item,smoke=smoke))
        print("SOURCE",side,j+1,len(rows[-1]),flush=True)
    guard.end_reader(ref)
    if smoke:
        print("REAL_CHECKPOINT_NO_QUERY_PASS",side,flush=True)
        b.save(ROOT/side/"source.json",dict(side=side,parent=q.PARENT,target_reads=0,
               U_label_reads=0,reserved_MiB=torch.cuda.max_memory_reserved()//2**20))
        return
    obs = torch.stack(rows)
    elapsed = time.monotonic()-start
    for k in q.KEYS:
        model = q.MarginGain(k,net,b.N[side]).eval()
        model.coeff.copy_(q.solve(obs,q.CONFIG[k]))
        d = ROOT/side/k
        d.mkdir()
        export(d/"final.pt",model)
        b.save(d/"frozen.json",dict(**signature(side,k),**size(model),fit_seconds=elapsed,
               file_bytes=(d/"final.pt").stat().st_size,peak_MiB=torch.cuda.max_memory_reserved()//2**20))
        print("FROZEN",side,k,flush=True)


def tasks():
    return dev.gain.tasks(root=ROOT,recipe=q)


if __name__=="__main__":
    if len(sys.argv)==1:
        dispatch(ROOT,tasks(),2*len(q.KEYS),"margin_gain_run.py","margin_gain_run.py",set,dev.Capacity())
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
                run_fit(side,mode=="prepare")
            elif mode=="predict":
                direct.predict(side,int(key[1:]),root=ROOT,recipe=q,loader=restore)
            else:
                raise ValueError("Wrong task")
