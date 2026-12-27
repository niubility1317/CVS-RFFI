"""Control the confidence of two-scale variance extrapolation on paired IQ."""
import sys
import time
import numpy as np
import torch

import os
import band_repair_run as dev
from band_repair_run import b, policy, export, load, size, direct, large
from cross_equalizer import rms, distance, advance
from reader_transfer_run import readers
from frozen_guide_run import FrozenStudy
from predict import decide

STUDY = os.environ.get("REC_NOISE_STUDY","NSE")
if STUDY=="NSE":
    import noise_extrapolation as q
    ROOT = b.RUNS/"20261226-phase1-iq-extrapolate-wisig-lora-m8-r01"
elif STUDY=="OPR":
    import odd_probe as q
    import probe_views
    ROOT = b.RUNS/"20261227-phase1-iq-oddprobe-wisig-lora-m8-r01"
elif STUDY=="HPA":
    import hardware_probe as q
    import probe_views
    ROOT = b.RUNS/"20261227-phase1-iq-hardware-wisig-lora-m8-r01"
elif STUDY=="SNG":
    import band_noise as q
    import probe_views
    ROOT = b.RUNS/"20261227-phase1-iq-bandnoise-wisig-lora-m8-r01"
elif STUDY=="CMX":
    import cycle_blend as q
    import probe_views
    ROOT = b.RUNS/"20261227-phase1-iq-cycleblend-wisig-lora-m8-r01"
elif STUDY=="PVS":
    import svd_front as q
    import svd_front_fit
    import probe_views
    ROOT = b.RUNS/"20261227-phase1-iq-svdfront-wisig-lora-m8-r01"
elif STUDY=="PWB":
    import period_prior as q
    import period_prior_fit
    import probe_views
    ROOT = b.RUNS/"20261227-phase1-iq-subspace-wisig-lora-m8-r01"
elif STUDY=="VPR":
    import projected_consistency as q
    import probe_views
    ROOT = b.RUNS/"20261227-phase1-iq-projected-wisig-lora-m8-r01"
elif STUDY=="CAG":
    import consensus_bias as q
    import probe_views
    ROOT = b.RUNS/"20261227-phase1-iq-consensus-wisig-lora-m8-r01"
elif STUDY=="RGC":
    import probe_reliability as q
    import probe_views
    ROOT = b.RUNS/"20261227-phase1-iq-reliability-wisig-lora-m8-r01"
else:
    raise ValueError("Unexpected noise probe study")



def signature(side,k):
    if side not in b.SIDES or k not in q.KEYS:
        raise ValueError("Invalid probe trial")
    if STUDY in ("CAG","RGC"):
        return dict(side=side,key=k,recipe=list(q.CONFIG[k]),parent_key=q.PARENT,
                    parent=str(large.ROOT/side/q.PARENT/"final.pt"),
                    cycle=str(b.RUNS/q.CYCLE/side/"CMX3"/"final.pt"),
                    seed=q.SEED+b.N[side],window=33,cap=.02 if STUDY=="CAG" else .04,
                    target_reads=0,U_label_reads=0,f_updated=False,new_steps=0,
                    source_only_diagnostics=300,forwards=6 if STUDY=="CAG" else 5)
    if STUDY=="VPR":
        return dict(side=side,key=k,recipe=list(q.CONFIG[k]),parent_key=q.PARENT,
                    parent=str(large.ROOT/side/q.PARENT/"final.pt"),
                    cycle=str(b.RUNS/q.CYCLE/side/"CMX3"/"final.pt"),
                    spectral=str(b.RUNS/q.SPECTRAL/side/"PWB1"/"final.pt"),
                    seed=q.SEED+b.N[side],ridge=.002,scale=.15,cap=.02,
                    target_reads=0,U_label_reads=0,f_updated=False,new_steps=0,
                    source_only_diagnostics=300,forwards=5 if q.CONFIG[k][1] else 1)
    if STUDY=="PWB":
        return dict(side=side,key=k,recipe=list(q.CONFIG[k]),parent_key=q.PARENT,
                    parent=str(large.ROOT/side/q.PARENT/"final.pt"),
                    power=str(b.RUNS/q.POWER_RUN/side/"PVS3"/"final.pt"),power_steps=2400,
                    target_reads=0,U_label_reads=0,f_updated=False,new_steps=0,
                    source_only_diagnostics=300,forwards=1,seed=q.SEED,
                    source_packets=3840,paired_channels=23040,observations=23040)
    if STUDY=="PVS":
        return dict(side=side,key=k,recipe=list(q.CONFIG[k]),parent_key=q.PARENT,
                    parent=str(large.ROOT/side/q.PARENT/"final.pt"),
                    target_reads=0,U_label_reads=0,f_updated=False,new_steps=q.STEPS,
                    source_only_diagnostics=300,forwards=1,seed=q.SEED,
                    source_packets=3840,paired_channels=23040,observations=49920)
    if STUDY=="CMX":
        return dict(side=side,key=k,recipe=list(q.CONFIG[k]),parent_key=q.PARENT,
                    parent=str(large.ROOT/side/q.PARENT/"final.pt"),
                    field=str(b.RUNS/q.CYCLE_RUN/side/"RPA7"/"final.pt"),field_steps=4800,
                    target_reads=0,U_label_reads=0,f_updated=False,new_steps=0,trainable=0,
                    source_only_diagnostics=300,forwards=5,directions=2,variances=[1],
                    seed=q.SEED+b.N[side],relative_cap=.12)
    if STUDY=="SNG":
        return dict(side=side,key=k,recipe=list(q.CONFIG[k]),parent_key=q.PARENT,
                    parent=str(large.ROOT/side/q.PARENT/"final.pt"),
                    cleaner=str(b.RUNS/q.DENOISER/side/"BVC1"/"final.pt"),cleaner_steps=7200,
                    target_reads=0,U_label_reads=0,f_updated=False,new_steps=0,trainable=0,
                    source_only_diagnostics=300,forwards=1,seed=2026122402)
    return dict(side=side,key=k,recipe=list(q.CONFIG[k]),parent_key=q.PARENT,
                parent=str(dev.BASES[q.PARENT]/side/q.PARENT/"final.pt"),target_reads=0,
                U_label_reads=0,f_updated=False,new_steps=0,trainable=0,
                source_only_diagnostics=300,directions=2,variances=[1,2] if STUDY=="NSE" else [1],
                forwards=9 if STUDY=="NSE" else 5,seed=q.SEED+b.N[side],relative_cap=.04)


def restore(side,k):
    d = ROOT/side/k
    meta = b.read(d/"frozen.json")
    if (any(meta.get(t)!=v for t,v in signature(side,k).items())
            or meta["file_bytes"]!=(d/"final.pt").stat().st_size):
        raise ValueError("Wrong probe or checkpoint")
    core = large.q.Factor(q.PARENT,b.N[side])
    model = load(d/"final.pt",q.Recovery(k,core,b.N[side])).eval().requires_grad_(False)
    if any(meta[field]!=v for field,v in size(model).items()):
        raise ValueError("Wrong deployment size")
    return model


def models_for(side):
    core = dev.backbone(side,q.PARENT).cuda().eval()
    if STUDY in ("CAG","RGC"):
        d = b.RUNS/q.CYCLE/side/"CMX3"
        info = b.read(d/"frozen.json")
        if (info["parent_key"]!=q.PARENT or info["key"]!="CMX3" or info["side"]!=side
                or info["file_bytes"]!=(d/"final.pt").stat().st_size or info["target_reads"]
                or info["U_label_reads"] or info["f_updated"] or info["new_steps"]):
            raise ValueError("Unexpected CMX3 origin")
        state = torch.load(d/"final.pt",map_location="cpu",weights_only=True)
        if not all(torch.equal(v.cpu(),state["backbone."+name]) for name,v in core.state_dict().items()):
            raise ValueError("CMX3 must use this BTL1")
        models = {k:q.Recovery(k,core,b.N[side]).cuda().eval().requires_grad_(False) for k in q.KEYS}
        for net in models.values():
            net.load_state_dict(state,strict=True)
        return models
    if STUDY=="VPR":
        components = {}
        for run,k,prefix in ((q.CYCLE,"CMX3","field."),(q.SPECTRAL,"PWB1","calibrator.")):
            d = b.RUNS/run/side/k
            info = b.read(d/"frozen.json")
            if (info["parent_key"]!=q.PARENT or info["key"]!=k or info["side"]!=side
                    or info["file_bytes"]!=(d/"final.pt").stat().st_size or info["target_reads"]
                    or info["U_label_reads"] or info["f_updated"] or info["new_steps"]):
                raise ValueError("Unverified source component")
            state = torch.load(d/"final.pt",map_location="cpu",weights_only=True)
            if not all(torch.equal(v.cpu(),state["backbone."+name]) for name,v in core.state_dict().items()):
                raise ValueError("Both components must share this exact BTL1")
            components[prefix] = {name[len(prefix):]:v for name,v in state.items() if name.startswith(prefix)}
            if k=="CMX3":
                vectors = state["vectors"]
        field = q.cmx.cycle_field.Field(b.N[side])
        prior = q.prior.Prior(b.N[side])
        field.load_state_dict(components["field."],strict=True)
        prior.load_state_dict(components["calibrator."],strict=True)
        models = {k:q.Recovery(k,core,b.N[side],field,prior).cuda().eval().requires_grad_(False) for k in q.KEYS}
        for model in models.values():
            model.vectors.copy_(vectors)
        return models
    if STUDY=="PWB":
        head = period_prior_fit.from_parent(side,core)
        return {k:q.Recovery(k,core,b.N[side],head).cuda().eval() for k in q.KEYS}
    if STUDY=="PVS":
        torch.manual_seed(q.SEED)
        head = q.Calibrator().cuda()
        return {k:q.Recovery(k,core,b.N[side],head).cuda().eval() for k in q.KEYS}
    if STUDY not in ("SNG","CMX"):
        return {k:q.Recovery(k,core,b.N[side]).cuda().eval() for k in q.KEYS}
    if STUDY=="CMX":
        import cycle_field_run as orig
        if orig.ROOT!=b.RUNS/q.CYCLE_RUN:
            raise ValueError("Require the source-frozen RPA study")
        fitted = orig.restore(side,"RPA7")
        head = fitted.field
    else:
        if os.environ.get("FRONT_STUDY")!="BVC":
            raise ValueError("Spectral front requires the BVC source fit")
        import paired_front_run as orig
        if orig.ROOT!=b.RUNS/q.DENOISER:
            raise ValueError("Mismatched BVC source root")
        fitted = orig.restore(side,"BVC1")
        head = fitted.cleaner
    state = core.state_dict()
    if not all(torch.equal(x,state[name].cpu()) for name,x in fitted.backbone.state_dict().items()):
        raise ValueError("The inherited operator uses a different BTL1")
    return {k:q.Recovery(k,core,b.N[side],head).cuda().eval() for k in q.KEYS}


@torch.no_grad()
def prepare(side):
    source = np.load(b.source_parent(side)/"R0"/(b.VIEWS[1]+".npy"),mmap_mode="r",allow_pickle=False)
    x = b.tensor(source[:24 if side=="lora" else 256,0])
    ref,exact,_ = b.get_reader(side)
    models = models_for(side)
    if STUDY=="PWB":
        period_prior_fit.fit(side,models,True)
    if STUDY=="PVS":
        svd_front_fit.fit(side,models,True)
    answers = q.grouped(models,x)
    for k,m in models.items():
        torch.testing.assert_close(answers[k][:4],m(x[:4]),atol=.001,rtol=.001)
        torch.testing.assert_close(answers[k][:1],m(x[:1]),atol=.001,rtol=.001)
        decide(ref,exact(answers[k][:4]),side)
    b.save(ROOT/side/"source.json",dict(side=side,parent=q.PARENT,target_reads=0,
           U_label_reads=0,reserved_MiB=torch.cuda.max_memory_reserved()//2**20))
    print("REAL_CHECKPOINT_NO_QUERY_PASS",side,q.PARENT,flush=True)


@torch.no_grad()
def freeze(side):
    start = time.monotonic()
    name = q.PARENT
    models = models_for(side)
    backbone = next(iter(models.values())).backbone
    extra = {}
    if STUDY=="PVS":
        extra = svd_front_fit.fit(side,models,False)
    if STUDY=="PWB":
        extra = period_prior_fit.fit(side,models,False)
    fit_seconds = time.monotonic()-start if STUDY in ("PVS","PWB") else 0.
    keys = q.KEYS
    refs = readers(side)
    guards = [FrozenStudy("FG04") for _ in refs]
    for guard,(_,ref,_,_) in zip(guards,refs,strict=True):
        guard.begin_reader(ref)
    ids = b.held_ids(side)
    waves,groups,_ = b.roles(side,"U_s")
    labels,which = np.unique(groups[ids],return_inverse=True)
    if len(np.unique(ids))!=300 or np.bincount(which).tolist()!=[60]*5:
        raise ValueError("Invalid source-only evaluation set")
    rx = torch.tensor(which.tolist(),device="cuda")
    x = b.tensor(waves[ids])
    x = x/rms(x)
    vectors = None if STUDY in ("SNG","CMX","PVS","PWB","VPR","CAG","RGC") else q.directions(b.N[side]).cuda()
    results = []
    for view in b.VIEWS:
        if view=="clean":
            y = s = x
        else:
            a = np.load(b.source_parent(side)/"R0"/(view+".npy"),mmap_mode="r",allow_pickle=False)
            y,s = b.tensor(a[:,0]),b.tensor(a[:,1])
        parts = []
        for clean,obs,signal in zip(x.split(24),y.split(24),s.split(24),strict=True):
            if STUDY in ("VPR","CAG","RGC"):
                z,step,weight,scale,outs = q.measure(models[keys[0]],obs,keys)
            elif STUDY in ("PVS","PWB"):
                z = backbone(obs)
                filtered,variance,weight = q.outputs(obs,models[keys[0]].calibrator,keys)
                step,scale = filtered[keys[-1]]-obs,variance.sqrt()
                outs = {k:backbone(t) for k,t in filtered.items()}
            elif STUDY=="CMX":
                z,step,noise,weight,scale = q.measure(models[keys[0]],obs)
                outs = {k:q.blend(k,z,step,noise,weight) for k in keys}
            elif STUDY=="SNG":
                z = backbone(obs)
                step,sigma = models[keys[0]].cleaner(obs)
                bands = q.components(obs,step)
                weight,scale = bands[2],sigma.mean(1,True)
                outs = {k:backbone(obs-q.remove(bands,k)) for k in keys}
            else:
                terms = q.probe(backbone,obs,vectors)
                z,step,weight,scale,_,_ = terms
                outs = q.evaluate(terms,keys)
            versions = (z,*[outs[k] for k in keys])
            batch = torch.cat([clean,*versions])
            matches = []
            for _,ref,exact,_ in refs:
                pred = torch.cat([decide(ref,exact(v),side) for v in batch.split(32)]).reshape(6,len(obs))
                matches.append(pred[1:]==pred[:1])
            hit = torch.stack(matches,-1)
            anchor = advance(signal) if view!="clean" and side=="wisig" else signal
            error = torch.stack([distance(t,clean,anchor) for t in versions])
            change = torch.stack([(rms(t-z)/rms(z)).flatten() for t in versions])
            stats = torch.stack((scale.flatten(),weight.mean(1),(rms(step)/rms(z)).flatten()))
            parts.append((hit,error,change,stats))
        hit,error,change,stats = (torch.cat(t,1) for t in zip(*parts))
        if not (error.isfinite().all() and change.isfinite().all() and stats.isfinite().all()):
            raise FloatingPointError("Nonfinite probe response")
        for r in range(5):
            mask = rx==r
            before = hit[0,mask]
            for i,k in enumerate((name,*keys)):
                new = hit[i,mask]
                results.append(dict(view=view,model=k,rx=int(labels[r]),n=int(mask.sum()),
                    agree=new.sum(0).tolist(),gain=(new&~before).sum(0).tolist(),
                    harm=(before&~new).sum(0).tolist(),all_agree=int(new.all(1).sum()),
                    mse=float(error[i,mask].mean()),change=float(change[i,mask].mean()),
                    probe_scale=float(stats[0,mask].mean()),agreement=float(stats[1,mask].mean()),
                    curvature=float(stats[2,mask].mean())))
        print("HELD",side,name,view,flush=True)
    for guard,(_,m,_,_) in zip(guards,refs,strict=True):
        guard.end_reader(m)
    elapsed = time.monotonic()-start
    b.save(ROOT/side/(name+".json"),dict(side=side,parent=name,reader_order=[a[0] for a in refs],
           by_rx=results))
    backbone.cpu()
    for k in keys:
        model = models[k].cpu()
        d = ROOT/side/k
        d.mkdir()
        export(d/"final.pt",model)
        b.save(d/"frozen.json",dict(**signature(side,k),**size(model),fit_seconds=fit_seconds,**extra,
                diagnostic_seconds=elapsed-fit_seconds,file_bytes=(d/"final.pt").stat().st_size,
                peak_MiB=torch.cuda.max_memory_reserved()//2**20))
        print("FROZEN",side,k,flush=True)


def tasks():
    if STUDY in ("OPR","HPA","SNG","CMX","PVS","PWB","VPR","CAG","RGC"):
        return probe_views.tasks(ROOT,q.KEYS)
    jobs = []
    for side in ("lora","wisig"):
        def add(stage,key,deps,files):
            jobs.append((side+"-"+stage+"-"+key,stage,[stage,side,key],[side+"-"+s for s in deps],
                         [ROOT/side/f for f in files]))
        add("prepare","source",[],["source.json"])
        add("fit","G0",["prepare-source"],[k+"/frozen.json" for k in q.KEYS])
        add("predict","G0",["fit-G0"],[k+"/complete.json" for k in q.KEYS])
        for k in q.KEYS:
            add("score",k,["predict-G0"],[k+"/paired.json"])
    return jobs


def required(stage,side):
    if STUDY in ("CAG","RGC"):
        if stage=="prepare":
            return 4200 if side=="lora" else 2800
        peak = b.read(ROOT/side/"source.json")["reserved_MiB"]
        return max(3800 if side=="lora" else 2600,int(1.3*peak)+1650)
    if STUDY in ("CMX","PVS","PWB","VPR") and stage in ("fit","predict"):
        peak = b.read(ROOT/side/"source.json")["reserved_MiB"]
        return max(5100 if side=="lora" else 3900,int(1.3*peak)+1800)
    return 8900 if side=="lora" else 5900


if __name__=="__main__":
    if len(sys.argv)==1:
        from rec_dispatch import dispatch as launch
        launch(ROOT,tasks(),8,"noise_extrapolation_run.py",required)
    else:
        policy()
        mode,side,key = sys.argv[1:]
        if [mode,side,key] not in [job[2] for job in tasks()]:
            raise ValueError("Unknown phase study")
        if mode=="score" and key=="join":
            for k in q.KEYS:
                probe_views.merge_one(ROOT/side/k,side,k)
        elif mode=="score":
            dev.score_one(side,key,folder=ROOT,keys=q.KEYS)
        else:
            if side=="wisig":
                import rx_run
                rx_run.bind()
            if mode=="prepare":
                prepare(side)
            elif mode=="fit":
                freeze(side)
            elif STUDY in ("OPR","HPA","SNG","CMX","PVS","PWB","VPR","CAG","RGC"):
                probe_views.predict(ROOT,side,int(key[4:]),q,restore)
            else:
                direct.predict(side,int(key[1:]),root=ROOT,recipe=q,loader=restore)
