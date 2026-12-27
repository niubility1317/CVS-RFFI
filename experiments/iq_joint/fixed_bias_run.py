"""Cross-fit single-packet fixed-point actions by source receiver, never by query."""
import sys
import time
import torch
import fixed_bias as q
import frame_guard_run as source
import probe_views
from frame_guard_run import b,dev,direct,large,export,load,policy,size,decide
from ramp_field import reference_rotation

ROOT = b.RUNS/"20261227-phase1-iq-fixedbias-wisig-lora-m8-r01"


def signature(side,k):
    if k not in q.KEYS or side not in b.SIDES:
        raise ValueError("Unexpected fixed-point policy")
    return dict(side=side,key=k,recipe=list(q.CONFIG[k]),parent_key=q.PARENT,
                parent=str(large.ROOT/side/q.PARENT/"final.pt"),packets=4800,source_observations=62400,
                noise_pairs=28800,folds=5,forwards=2,target_reads=0,U_label_reads=0,
                f_updated=False,new_steps=0,cells=q.CELLS,max_relative=.02)


def restore(side,k):
    p = ROOT/side/k
    meta = b.read(p/"frozen.json")
    if (any(meta.get(t)!=v for t,v in signature(side,k).items())
            or meta["file_bytes"]!=(p/"final.pt").stat().st_size):
        raise ValueError("Unexpected source policy")
    net = load(p/"final.pt",q.Recovery(k,large.q.Factor(q.PARENT,b.N[side]),b.N[side])).eval().requires_grad_(False)
    if any(meta[k]!=v for k,v in size(net).items()) or not net.table.isfinite().all():
        raise ValueError("Invalid policy payload")
    return net


def estimate(cell,event):
    if event.shape!=(len(cell),2,4) or not len(cell) or not event.isfinite().all():
        raise ValueError("Incomplete sign pairs")
    n = torch.bincount(cell,minlength=q.CELLS)
    total = event.new_zeros(q.CELLS,2,4).index_add_(0,cell,event)
    return (total+64*event.mean(0))/(n[:,None,None]+64)


def crossfit(cell,event,rx,views):
    # Compute one prediction for each observation using the other four receivers.
    pred = torch.empty_like(event)
    recorded = []
    for held in rx.unique():
        mask = rx==held
        table = estimate(cell[~mask],event[~mask])
        pred[mask] = table[cell[mask]]
    for k in q.KEYS:
        action = q.action(k,pred)
        def chosen(t):
            return (t[:,0]*(action<0)[:,None]+t[:,1]*(action>0)[:,None])
        obs,expected = chosen(event),chosen(pred)
        for h in rx.unique():
            for j,name in enumerate((*b.VIEWS,"six")):
                mask = (rx==h)&((views!=0) if name=="six" else views==j)
                if not mask.any():
                    raise ValueError("Empty held receiver")
                g,a,c,err = obs[mask].sum(0).tolist()
                p,r,v,_ = expected[mask].sum(0).tolist()
                recorded.append(dict(key=k,rx=int(h),view=name,n=int(mask.sum()),
                    negative=int((action[mask]<0).sum()),positive=int((action[mask]>0).sum()),
                    gain=int(g),lost_repairs=int(a),lost_common=int(c),net=int(g-a-c),
                    estimate=p-r-v,expected_gain=p,expected_repair_loss=r,expected_common_loss=v,
                    brier=(obs[mask,:3]-expected[mask,:3]).square().mean(0).tolist(),
                    wave_improvement=err/int(mask.sum())))
    return recorded


def events(y,z,x,second,reader):
    _,step,cell = q.describe(y,z,second)
    unit = z/q.rms(z)
    clean = x/q.rms(x)
    clean = q.align(clean*reference_rotation(clean,unit),unit)
    error = q.tangent(unit,clean-unit,True)
    target = reader(x)
    orig,old = reader(y)==target,reader(z)==target
    records = []
    for sign in (-1.,1.):
        new = reader(z+sign*step)==target
        diff = error-sign*step/q.rms(z)
        gain = (error.abs().square()-diff.abs().square()).mean(1)
        records.append(torch.stack((~old&new,old&~new&~orig,old&~new&orig,gain),1))
    return cell,torch.stack(records,1)


@torch.no_grad()
def fit(side,smoke):
    start = time.monotonic()
    ids,groups = source.assignment(side)
    parent = dev.backbone(side,q.PARENT).eval().requires_grad_(False).cuda()
    ref,exact,_,guard = direct.bank.first.frozen_reader(side)
    def reader(t):
        return decide(ref,exact(t),side)
    batch = 24 if side=="lora" else 256
    rows = []
    for j in range(1 if smoke else 16):
        item = source.bank.source(side,j,ids)
        data = item["data"]
        current = groups[item["ids"]]
        if current.unique(return_counts=True)[1].tolist()!=[60]*5:
            raise ValueError("Invalid physical source fold")
        for ix in torch.arange(batch if smoke else 3900).split(batch):
            phys = torch.where(ix<3600,(ix%1800)//6,ix-3600)
            x,y,z = (data[k][ind].cuda() for k,ind in (("y",3600+phys),("y",ix),("final",ix)))
            if smoke:
                torch.testing.assert_close(parent(y),z,atol=.002,rtol=.002)
            cell,event = events(y,z,x,parent(z),reader)
            view = torch.where(ix<3600,1+ix%6,0)
            rows.append((cell.cpu(),event.cpu(),current[phys],view))
        print("FIT",side,j+1,round(time.monotonic()-start,1),flush=True)
    guard.end_reader(ref)
    cell,event,rx,view = (torch.cat(col) for col in zip(*rows,strict=True))
    table = estimate(cell,event)
    models = {k:q.Recovery(k,parent,b.N[side]).cuda().eval() for k in q.KEYS}
    for net in models.values():
        net.table.copy_(table)
    if smoke:
        actions = q.grouped(models,y)
        for k,net in models.items():
            torch.testing.assert_close(actions[k][:1],net(y[:1]),rtol=.001,atol=.001)
        b.save(ROOT/side/"source.json",dict(side=side,target_reads=0,U_label_reads=0,
               reserved_MiB=torch.cuda.max_memory_reserved()//2**20))
        print("REAL_CHECKPOINT_NO_QUERY_PASS",side,flush=True)
        return
    if len(cell)!=62400 or rx.unique(return_counts=True)[1].tolist()!=[12480]*5:
        raise ValueError("Missing paired data")
    seconds = time.monotonic()-start
    held = crossfit(cell,event,rx,view)
    b.save(ROOT/side/"calibration.json",dict(count=torch.bincount(cell,minlength=q.CELLS).tolist(),
           rates=table.tolist(),held=held))
    for k,model in models.items():
        d = ROOT/side/k
        d.mkdir()
        export(d/"final.pt",model.cpu())
        b.save(d/"frozen.json",dict(**signature(side,k),**size(model),fit_seconds=seconds,
               diagnostic_seconds=time.monotonic()-start-seconds,file_bytes=(d/"final.pt").stat().st_size,
               peak_MiB=torch.cuda.max_memory_reserved()//2**20))
        print("FROZEN",side,k,flush=True)


def required(stage,side):
    if stage=="prepare":
        return 5500 if side=="lora" else 3400
    peak = b.read(ROOT/side/"source.json")["reserved_MiB"]
    return max(3500 if side=="lora" else 2400,int(1.3*peak)+1600)


if __name__=="__main__":
    jobs = probe_views.tasks(ROOT,q.KEYS)
    if len(sys.argv)==1:
        from rec_dispatch import dispatch
        dispatch(ROOT,jobs,8,"fixed_bias_run.py",required)
    else:
        policy()
        mode,side,key = sys.argv[1:]
        if [mode,side,key] not in [t[2] for t in jobs]:
            raise ValueError("Unknown fixed-point job")
        if mode=="score" and key=="join":
            for k in q.KEYS:
                probe_views.merge_one(ROOT/side/k,side,k)
        elif mode=="score":
            dev.score_one(side,key,folder=ROOT,keys=q.KEYS)
        else:
            if side=="wisig":
                import rx_run
                rx_run.bind()
            if mode in ("prepare","fit"):
                fit(side,mode=="prepare")
            else:
                probe_views.predict(ROOT,side,int(key[4:]),q,restore)
