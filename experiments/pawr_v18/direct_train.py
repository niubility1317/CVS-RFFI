"""One launch per domain. Train from fresh parameters, then freeze a single deployment file."""
import json
import sys
from pathlib import Path
import time
import torch
from torch import nn
from torch.nn import functional as F

if __package__:
    from . import direct_model as dm
else:
    import direct_model as dm

SEED = 2026122461
STEPS = 3200
DIRECTION_STEPS = 2400
BASELINE = "20261213-phase1-pawr-private-directions-lora-wisig-s2026122323-r01"


def waveform_loss(t, target):
    """Keep the transmitted gauge; compare local spectra at three native resolutions."""
    power = target.abs().square().mean(-1).clamp_min(1e-6)
    error = (t[:,1:]-target[:,None]).abs().square().mean(-1)/power[:,None]
    iq = error[:,(1,3)].sum(1)+.2*error[:,(0,2)].sum(1)
    spectra = []
    z = torch.cat((target[:,None],t[:,(2,4)]),1)
    for size in (64,128,256):
        window = torch.hann_window(size, device=t.device, dtype=t.real.dtype)
        frames = z.unfold(-1,size,size//2)*window
        p = torch.fft.fft(frames,norm="ortho").abs().square()
        scale = p[:,:1].mean((-2,-1),keepdim=True).clamp_min(1e-4)
        logp = torch.log1p(p/scale)
        spectra.append((logp[:,1:]-logp[:,:1]).square().mean((-2,-1)).sum(1))
    return (iq+.05*torch.stack(spectra).mean(0)).mean()


def train_front(v, front, pairs, count, recipe):
    sync = v.h.weak.sync
    if recipe == "waveform":
        # Front provides time-aligned IQ to the solver. Initialize its residual delay at zero.
        kernel = front.dura.frozen.estimator.initial_kernel
        kernel.zero_()
        kernel[0] = 1
    obs = torch.cat([y for y, _, _ in pairs])
    truth = torch.cat([x for _, _, x in pairs])
    lags = torch.cat([sync.peak_lag(y.cuda(), x.cuda())[0].cpu()
                      for y,x in zip(obs.split(64), truth.split(64), strict=True)])
    opt = torch.optim.AdamW(front.parameters(), lr=.001, weight_decay=.01)
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS, eta_min=2.e-5)
    rng = torch.Generator().manual_seed(SEED)
    for step in range(1, STEPS+1):
        idx = torch.randint(len(obs), (count,), generator=rng)
        y, x, lag = obs[idx].cuda(), truth[idx].cuda(), lags[idx].cuda()
        opt.zero_grad(set_to_none=True)
        logits = front.timer(y)
        predicted = logits.detach().argmax(1)-sync.SPAN
        # One continuous optimizer. Transfer supervision from known paired lag to measured lag.
        use = torch.rand((len(y),), generator=rng).cuda() < min(1., 2.*step/STEPS)
        t = front(y, torch.where(use, predicted, lag))
        if recipe == "waveform":
            paired = waveform_loss(t,x)
        else:
            errors = [v.q.dual.simple_loss(w,t[:,0],x) for w in t.unbind(1)[1:]]
            paired = errors[1]+errors[3]+.2*(errors[0]+errors[2])
        loss = paired+F.cross_entropy(logits, lag+sync.SPAN)
        loss.backward()
        for m in (front.timer,front.dura,front.gain):
            nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        lr.step()
        if step == 1 or step%400 == 0:
            print("FRONT",step,float(loss.detach()),float((predicted==lag).float().mean()),flush=True)
    front.eval().requires_grad_(False)


@torch.no_grad()
def targets(v, front, pairs, batch):
    pool = []
    for y,z,x in pairs:
        for a,b,c in zip(y.split(batch),z.split(batch),x.split(batch),strict=True):
            tr = v.p.cf.training_triplet(a.cuda(),b.cuda())
            # Use the factual input's inferred clock on each counterfactual. No second alignment.
            lag = front.timer.predict(tr[:,0]).repeat_interleave(3)
            t = front(tr.flatten(0,1), lag).reshape(len(a),3,5,-1)
            terms,_ = v.p.cf.output_targets(t[:,:,(2,4)].transpose(1,2),c.cuda())
            if not torch.isfinite(terms).all():
                raise ValueError("Nonfinite direction labels")
            pool.append((t[:,:2].contiguous().cpu(),terms.cpu()))
    return [torch.cat(column) for column in zip(*pool,strict=True)]


def train_directions(v, values, count):
    heads = nn.ModuleList([v.p.r.Recovery(),v.p.r.Recovery()]).cuda()
    rng = torch.Generator().manual_seed(SEED+1)
    opt = torch.optim.AdamW(heads.parameters(), lr=.0012, weight_decay=.01)
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, DIRECTION_STEPS, eta_min=2.e-5)
    for step in range(1,DIRECTION_STEPS+1):
        states,ref,terms = v.p.sample(values,rng,count)
        opt.zero_grad(set_to_none=True)
        losses = []
        for head,mode in zip(heads,("decorrelated","local"),strict=True):
            estimate = v.p.estimate(head,states,ref)
            losses.append(v.p.objective(estimate,v.p.targets(terms,ref,mode),ref,mode))
        sum(losses).backward()
        for head in heads:
            nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        lr.step()
        if step == 1 or step%600 == 0:
            print("DIRECTIONS",step,[float(loss.detach()) for loss in losses],flush=True)
    return heads.eval().requires_grad_(False)


def utility(v, reader, waves, labels, limit, classes):
    logits = v.q.study.classified(reader,waves,limit,classes)
    hit,margin = v.h.weak.labels(logits,labels)
    return .88*margin/(2.+margin.abs())+.12*hit.float(), hit, margin


def excluded(params, fold):
    # Every score used to supervise routing comes from a head excluding that physical group.
    # Repeat the held-out estimate to keep the exact V18 readout shape (zero within-fold SD).
    return [[[members[fold]]*4 for members in arm] for arm in params]


def paired_fits(v,x,y,groups):
    models = []
    for k in range(4):
        take = groups.repeat(3)!=k
        models.append(v.d.r.paired_ridge(x.reshape(2,2880,-1)[:,take],y.reshape(2,2880,-1)[:,take],.25,False))
    return models


@torch.no_grad()
def decisions(v,front,heads,reader,clean,panels,folds,batch,classes):
    # Order: draw A suburban, A urban, B suburban, B urban. Shared clean labels for all draws.
    limit = 64 if classes==10 else 256
    labels = torch.cat([reader(x.cuda()).argmax(1).cpu() for x in clean.split(batch)])
    samples = []
    for view in panels:
        for y,h,f in zip(view.split(batch),labels.split(batch),folds.split(batch),strict=True):
            t = front(y.cuda())
            data = dm.pack(t)
            sides = []
            for k in range(2):
                arms,feats,_ = v.arm_data(data,k,heads)
                _,hit,margin = utility(v,reader,v.probes(data["pair"][:,k],arms),h.cuda(),limit,classes)
                sides.append((feats,v.targets(hit,margin),hit,data["allow"][:,k]))
            samples.append((*[torch.stack(z,1).cpu() for z in zip(*sides,strict=True)],f))
        print("SIGNED_PROBES",len(samples),flush=True)
    params,_ = v.fit([torch.cat(z) for z in zip(*samples,strict=True)])
    held = [v.c.deploy(excluded(params,k),"cuda") for k in range(4)]
    results = []
    for view in [*panels,clean]:
        features = []
        for k in range(4):
            for i in (folds==k).nonzero().flatten().split(batch):
                y = view[i].cuda()
                t = front(y)
                corrected,_ = dm.candidates(v,t,heads,held[k])
                trials = torch.cat((y[:,None],t[:,(2,4)],corrected),1)
                u,_,_ = utility(v,reader,trials,labels[i].cuda(),limit,classes)
                features.append((i,dm.features(y,t).cpu(),(u[:,1:]-u[:,:1]).cpu()))
        indices,x,y = [torch.cat(z) for z in zip(*features)]
        if not torch.equal(indices.sort().values,torch.arange(len(clean))):
            raise ValueError("Incomplete held-fold routing labels")
        results.append((x[indices.argsort()],y[indices.argsort()]))
    # Same clean controls on both draws. Compare reference-only vs actual post-fusion utility.
    x,y = [torch.cat(z) for z in zip(*(results[i] for i in (0,1,4,2,3,4)))]
    return params, paired_fits(v,x,y[:,:2],folds), paired_fits(v,x,y[:,2:],folds)


def export(v,root,side,front,heads,params,post,sample):
    path = root/"final.pt"
    state = dict(schema="pacr_direct_1",side=side,length=front.length,front=front.state_dict(),
                 directions=heads.state_dict(),marginal=params,policy=post)
    with path.open("xb") as stream:
        torch.save(state,stream)
    frozen = dm.Frozen(path,"cuda")
    with torch.no_grad():
        t = front(sample)
        corrected,_ = dm.candidates(v,t,heads,v.c.deploy(params,"cuda"))
        reference = dm.route(v,dm.features(sample,t),deploy(post),sample,corrected)[0]
        found = frozen(sample)
        torch.testing.assert_close(reference,found,rtol=1e-5,atol=1e-6)
        if not torch.isfinite(found).all() or any(p.requires_grad for m in (frozen.front,frozen.heads) for p in m.parameters()):
            raise ValueError("Deployment reload check failed")
    print("RESTORER_FROZEN",side,path.stat().st_size,flush=True)
    return frozen


def deploy(policy):
    return [tuple(w.cuda() for w in member) for member in policy]


@torch.no_grad()
def assess(v,project,side,root,frozen,pre,reader,classes,batch):
    # Separate comparison only after reload. No historical model loads or empirical selection.
    bank,rows = v.h.a.panels(project,side)[0]
    pre = deploy(pre)
    records = []
    for j,view in enumerate(v.h.views(project,side,bank,rows,0,18)):
        if j==0:
            labels = torch.cat([reader(x.cuda()).argmax(1).cpu() for x in view.split(batch)])
        panel = []
        for y,h in zip(view.split(batch),labels.split(batch),strict=True):
            y = y.cuda()
            out,t,x,waves,k,active,dose = frozen.recover(y,diagnostics=True)
            before,_,_ = dm.route(v,x,pre,y,waves)
            candidates = torch.stack((y,t[:,2],t[:,4],v.u.at(t[:,(2,4)],k),before,out),1)
            _,hit,_ = utility(v,reader,candidates,h.cuda(),batch*2,classes)
            panel.append(torch.cat((hit.long(),k[:,None],active[:,None],(dose*10000).round().long()[:,None]),1).cpu())
        records.append(torch.cat(panel))
        print("SOURCE_REPLAY",j,flush=True)
    data = torch.stack(records)
    if data.shape != (13,450,9):
        raise ValueError("Missing source rows")
    torch.save(data,root/"replay.pt")
    # Reference records are immutable paired hit flags, never training inputs.
    ref = torch.load(project/"runs"/BASELINE/side/"effects-0.pt",map_location="cpu",weights_only=True)
    if ref["side"]!=side or ref["group"]!=0 or len(ref["panels"])!=13:
        raise ValueError("Wrong original source benchmark")
    old = torch.stack([torch.stack((panel[0][:,int(side=="lora")],panel[0][:,2],
                       panel[1][:,ref["methods"].index("marginal"),ref["actions"].index("full")]),1)
                       for panel in ref["panels"]])
    names = ("raw","dura","gain","reference","pre","post","original","heads_only","v18")
    result = {}
    for name,idx in (("clean",slice(0,1)),("archive",slice(1,7)),("redraw",slice(7,13)),("disturbed",slice(1,13))):
        z = data[idx].flatten(0,1)
        hit = torch.cat((z[:,:6].bool(),old[idx].flatten(0,1).bool()),1)
        yes = hit[:,5:6]
        result[name] = dict(n=len(z),counts=dict(zip(names,hit.sum(0).tolist())),
            fixed=dict(zip(names,(yes&~hit).sum(0).tolist())),harmed=dict(zip(names,(~yes&hit).sum(0).tolist())),
            active=int(z[:,7].sum()),gain_reference=int(z[:,6].sum()))
    return result


def fit_and_freeze(v, root, side, reader_factory, pair_source, decision_source, recipe):
    """The training boundary: no history, benchmark records or old restoration weights."""
    if recipe not in ("aligned","waveform"):
        raise ValueError("Unknown pairing recipe")
    length,classes,batch = {"wisig":(256,6,96),"lora":(8192,10,16)}[side]
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    front = dm.Front(length).cuda()
    reader = reader_factory()
    probe = torch.randn(4,length,dtype=torch.complex64,device="cuda")
    with torch.no_grad():
        assert reader(front(probe)[:,2].contiguous()).shape==(4,classes)
    print("SMOKE_PASS",side,flush=True)
    pairs = list(pair_source())
    if len(pairs)!=3 or any(len(p)!=3 for p in pairs):
        raise ValueError("Expected three triples")
    n = len(pairs[0][0])
    if not n or any(z.shape!=(n,length) for p in pairs for z in p):
        raise ValueError("Expected clean and two practical source views")
    base = 48 if length==256 else 4
    train_front(v,front,pairs,base*min(4,max(1,n//1800)),recipe)
    # A bounded subset controls the memory needed for signed trajectory pairs.
    if n > 1800:
        keep = torch.randperm(n,generator=torch.Generator().manual_seed(SEED+2))[:1800]
        pairs = [(a[keep],b[keep],c[keep]) for a,b,c in pairs]
    values = targets(v,front,pairs,batch//2)
    heads = train_directions(v,values,24 if length==256 else 6)
    del pairs,values
    clean,views,groups = decision_source()
    if groups.shape!=(960,) or not torch.equal(torch.bincount(groups),torch.full((4,),240,dtype=torch.long)):
        raise ValueError("Unexpected physical folds")
    if len(views)!=4 or any(x.shape!=(960,length) for x in [clean,*views]):
        raise ValueError("Expected paired sector draws")
    params,pre,post = decisions(v,front,heads,reader,clean,views,groups,batch,classes)
    frozen = export(v,root,side,front,heads,params,post,probe)
    return frozen,pre,reader,classes,batch,n


def train_from_pairs(root, side, reader_factory, waveform_ids, decision_ids, pair_source, decision_source,
                     *, recipe="aligned"):
    """Fit from one domain's authorized U tensors in a fresh output folder.

    Both ID lists are physical packet IDs, in the same order as the corresponding
    tensors. The classifier factory returns a frozen, same-domain IQ->logits function.
    Callbacks return the three waveform triples and the four decision views described
    in docs/PACR_NET.md. Neither callback needs a restoration model.
    """
    if side not in ("wisig","lora"):
        raise ValueError("A single native domain is required")
    def physical(ids):
        return set(ids.tolist() if hasattr(ids, "tolist") else ids)
    a,b = physical(waveform_ids), physical(decision_ids)
    if not a or len(a)!=len(waveform_ids) or (len(decision_ids),len(b))!=(960,960) or a&b:
        raise ValueError("Source roles must be unique and physically disjoint")
    from experiments.pamf_lora_main import pawr_split_private_directions as v
    root = Path(root)
    root.mkdir(parents=True,exist_ok=False)
    def checked_pairs():
        for group in pair_source():
            if any(len(z)!=len(a) for z in group):
                raise ValueError("Number of paired IQ rows differs from the supplied physical IDs")
            yield group
    return fit_and_freeze(v,root,side,reader_factory,checked_pairs,decision_source,recipe)[0]


def run(project, root, side, recipe="aligned", scope="pilot"):
    import retrain
    start = time.monotonic()
    v = retrain.setup(project)

    def make_reader():
        if side == "wisig":
            from experiments.cric_dura_comparison.bootstrap import activate
            runtime = project/"releases"/v.q.dual.identity.WISIG_RELEASE/"runtime.json"
            activate(json.loads(runtime.read_text()))
        return v.q.dual.identity.reader(project,side)

    def paired():
        nonlocal fit,rows
        bank,ids,fit,rows,_ = v.h.weak.roles(project,side)
        if scope=="expanded":
            from expanded_source import source_pairs
            return source_pairs(v,project,side,fit,rows)
        if scope!="pilot":
            raise ValueError("Unexpected source scope")
        return v.p.r.trace.trace_views(project,side,bank,ids)

    def decision_views():
        folds = v.d.old.p.s.fit_groups(fit,rows)
        mask = folds>=0
        views = []
        for fn in (v.q.prior.prev.source_views,v.d.f.replicate):
            source = iter(fn(project,side,fit,rows))
            clean = next(source)[mask]
            views.extend(a[mask] for a in source)
        return clean,views,folds[mask]

    fit = rows = None
    frozen,pre,reader,classes,batch,n = fit_and_freeze(v,root,side,make_reader,paired,decision_views,recipe)
    elapsed = time.monotonic()-start
    result = assess(v,project,side,root,frozen,pre,reader,classes,batch)
    summary = dict(side=side,recipe=recipe,seed=SEED,initialization="scratch",old_restoration_weights=0,
                   front_steps=STEPS,direction_steps=DIRECTION_STEPS,fit_seconds=elapsed,
                   total_seconds=time.monotonic()-start,peak_bytes=torch.cuda.max_memory_allocated(),
                   waveform_packets=n,direction_packets=min(1800,n),decision_packets=960,held_packets=450,results=result)
    with (root/"source.json").open("x") as stream:
        json.dump(summary,stream,indent=2)
    print("COMPLETE",side,result["disturbed"],flush=True)


if __name__=="__main__":
    run(Path(sys.argv[1]),Path(sys.argv[2]),*sys.argv[3:])
