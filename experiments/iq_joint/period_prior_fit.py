"""Source-only moments of the transmitted sequence after the simulated channel, before new noise."""
import torch
import frame_guard_run as source
import channel_teacher as teacher
import period_prior as q


def from_parent(side,core):
    b = source.b
    n = b.N[side]
    folder = b.RUNS/q.POWER_RUN/side/"PVS3"
    meta = b.read(folder/"frozen.json")
    if (meta["side"]!=side or meta["key"]!="PVS3" or meta["parent_key"]!=q.PARENT
            or meta["seed"]!=q.SEED or meta["updates"]!=2400 or meta["paired_channels"]!=23040
            or meta["source_packets"]!=3840 or meta["target_reads"] or meta["U_label_reads"]
            or meta["f_updated"] or meta["file_bytes"]!=(folder/"final.pt").stat().st_size):
        raise ValueError("Power estimate requires the frozen source-only PVS fit")
    state = torch.load(folder/"final.pt",map_location="cpu",weights_only=True)
    if not all(torch.equal(t.cpu(),state["backbone."+k]) for k,t in core.state_dict().items()):
        raise ValueError("Power estimate has a different parent model")
    head = q.Prior(n)
    prefix = "calibrator.power."
    head.power.load_state_dict({k[len(prefix):]:v for k,v in state.items() if k.startswith(prefix)},strict=True)
    return head.cuda().eval().requires_grad_(False)


@torch.no_grad()
def fit(side,models,smoke):
    ids,groups = source.assignment(side)
    head = next(iter(models.values())).calibrator
    if any(m.calibrator is not head for m in models.values()):
        raise ValueError("Require shared source statistics")
    width = head.n//head.p*head.p
    moments = {}
    n = 0
    def accumulate(name,x):
        flat = x.contiguous().reshape(-1,x.size(-1))
        moment = flat.mH@flat
        if name not in moments:
            moments[name] = torch.zeros_like(moment,dtype=torch.complex128)
        moments[name].add_(moment)
    for j in range(1 if smoke else 16):
        item = source.bank.source(side,j,ids)
        train,_ = source.split(item,groups,8 if side=="wisig" else 4)
        ix = teacher.indices(train)
        signal = teacher.channel(side,j,ids,item,ix)
        x = signal.cuda()
        x = x/q.rms(x)
        accumulate("cycle",x[:,:width].reshape(len(x),-1,head.p))
        if width!=head.n:
            accumulate("end",x[:,width:])
        n += len(x)
        print("DESIGN",side,j+1,n,flush=True)
    if n!=(1440 if smoke else 23040):
        raise ValueError("Wrong training channel count")
    counts = {k:head.set_moment(k,t) for k,t in moments.items()}
    print("FIT",side,n,counts,flush=True)
    return dict(design_rows=n,updates=0,covered_modes=counts)
