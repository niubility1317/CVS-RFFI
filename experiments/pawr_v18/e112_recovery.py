"""Matched LoRa Full experiment for the frozen satellite-augmented E112 classifier."""
import sys
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from time import monotonic
import numpy as np
import torch
from torch.nn import functional as F
from chirp_recovery import ChirpRecovery

TOOLS = "20261214-phase1-lora-pawr-refit-s2026092702-m2-r01-release"
SAT = "20261213-phase1-lora-pamf18-sat-m3-r02"
SEED = 2026122491
STEPS = 4200
ARMS = ["raw","spectral","coherent","joint"]
READER = 2026092702


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def save(p, data):
    with p.open("x",encoding="utf8") as f:
        json.dump(data,f,indent=2)


def tensor(x):
    buf = bytearray(np.ascontiguousarray(x,dtype=np.complex64).tobytes())
    return torch.view_as_complex(torch.frombuffer(buf,dtype=torch.float32).view(*x.shape,2)).cuda()


def bind(project):
    global api, phys, sim, views, full
    rel = project/"releases"/TOOLS
    sys.path[:0] = [str(rel),str(rel/"code")]
    from experiments.pamf_lora_main import pawr_refit as api, packet_physics as phys, full_packet_views as full
    from leo_practical import channel as sim
    views = tuple(api.VIEWS)
    # The existing release supplies DSP functions only. Its restoration models are never loaded.
    cfg = read(rel/"runtime.json")
    return {k:cfg[k] for k in ("frozen_sources","reader_release","fixed_clean_cache","project","source_root")}


def teacher(project, rt):
    from experiments.pamf_lora_main import pamf18_sat
    w = pamf18_sat.setup(rt)
    folder = project/"runs"/SAT/"F"/f"pamf-{READER}"
    meta, cfg = read(folder/"complete.json"), read(folder/"resolved.json")
    pamf18_sat.validate(meta,READER,folder.name)
    if (meta["frozen"]["epoch"]!=112 or cfg["initialization"]!="scratch" or
        cfg["satellite_ce"]!=.68 or cfg["satellite_draws"]!=2 or
        cfg["backbone_seed"]!=w.BACKBONE_SEEDS[READER] or cfg["row"]!=w.TUNE_ROWS["full_lr_strong"]):
        raise ValueError("Expected the designated satellite E112 reader")
    reader = w.Reader("cuda:0",seed=READER)
    reader.load_state_dict(torch.load(folder/"best.pt",map_location="cpu",weights_only=True),strict=True)
    with np.load(folder/"normalization.npz",allow_pickle=False) as f:
        stats=f["median"],f["scale"]
    reader.eval().requires_grad_(False)

    def exact(z):
        packet = np.from_dlpack(z.detach().contiguous().cpu())
        features=w.dsp.encode(w.dsp.aperture(packet),"full")
        return w.tensor(w.dsp.normalize(features,stats),"cuda:0")
    return reader,exact,api.projector(w,stats)


def simulate(interval):
    a,b = interval
    out = np.empty((b-a,8192),dtype=np.complex64)
    for i in range(a,b):
        scene = views[int(_levels[i])]
        rx = str(_rx[i])
        x,_ = sim.normalize_input(_wave[i])
        cfg = phys.channel(scene)
        seed = sim.stable_seed(SEED,"paired-source",scene,rx,str(i))
        hw = phys.hardware(scene,"paired-source/"+rx)
        d = cfg.fractional_delay_half_length
        y,meta = sim.ChannelStream(cfg,seed,hw).process(np.pad(x,(0,d)),preceding_context=np.zeros(phys.CONTEXT,dtype=x.dtype))
        if meta["channel_equalization_applied"] or meta["numerical_filter_latency_samples"]!=d:
            raise ValueError("Unexpected channel timing or EQ")
        out[i-a]=y[d:d+8192]
    return out


def train_pairs(src):
    global _wave,_rx,_levels
    _wave,_rx,_,_ = full.source_role(src,full.source_contract(src),"U_s")
    if len(_wave)!=25200:
        raise ValueError("Unexpected U count")
    rng=np.random.default_rng(SEED)
    _levels=np.empty(25200,dtype=np.int32)
    hold=np.zeros(25200,dtype=bool)
    for rx in np.unique(_rx):
        ids=rng.permutation(np.flatnonzero(_rx==rx))
        if len(ids)!=5040:
            raise ValueError("Unexpected U receiver")
        hold[ids[-480:]]=True
        _levels[ids]=np.resize(np.arange(1,7),len(ids))
    noisy=np.empty_like(_wave)
    spans=[(i,min(i+48,len(_wave))) for i in range(0,len(_wave),48)]
    with ProcessPoolExecutor(6,mp_context=get_context("fork")) as pool:
        for (a,b),block in zip(spans,pool.map(simulate,spans),strict=True):
            noisy[a:b]=block
            if b%2400==0 or b==len(_wave):
                print("SOURCE_PAIRS",b,flush=True)
    return _wave,noisy,hold


def distill(teacher, project, clean, obs, models, perturb):
    with torch.no_grad():
        target = project(clean)
        logits,embedding=teacher(target)
        prob=logits.softmax(1)
        conf,pseudo=prob.max(1)
    band,time,joint=models(obs)
    # Reconstruct the sample values first. Alternating solo-path supervision keeps each useful.
    solo = time if perturb else band
    restored=torch.cat((joint,solo))
    encoded=project(restored)
    pred,features=teacher(encoded)
    k=len(clean)
    truth=prob.repeat(2,1)
    feature=(1.-F.cosine_similarity(features,embedding.repeat(2,1)))
    kl=F.kl_div(pred.log_softmax(1),truth,reduction="none").sum(1)
    hard=F.cross_entropy(pred,pseudo.repeat(2),reduction="none")*(conf.repeat(2)>=.95)
    detail=F.smooth_l1_loss(encoded,target.repeat(2,1,1,1),reduction="none").mean((1,2,3))
    relative=(restored-obs.repeat(2,1)).abs().square().mean(1)/obs.abs().square().mean(1).repeat(2).clamp_min(1e-9)
    # Downweight uncertain clean decisions, retain waveform and detail losses on every example.
    scores=conf.repeat(2)*(.8*kl+.65*feature)+.35*hard+.6*detail+.2*relative
    loss=scores[:k].mean()+.3*scores[k:].mean()
    loss=loss+2.*relative[k-4:k].mean()+.25*kl[k-4:k].mean()
    return loss, int((conf>=.95).sum())


def run_source(project,out,rt):
    torch.manual_seed(SEED)
    src=Path(rt["source_root"])
    reader,exact,project_iq=teacher(project,rt)
    network=ChirpRecovery().cuda()
    sample=tensor(full.native(src,"U_s",25200)[:8])
    reference=exact(sample)
    with torch.no_grad():
        err=(reference-project_iq(sample)).abs().mean().item()
        if err>.002 or reader(reference)[0].shape!=(8,10):
            raise ValueError("E112 DSP mismatch")
    loss,_=distill(reader,project_iq,sample,sample,network,True)
    loss.backward()
    for group in (network.gates,network.decode):
        if not torch.isfinite(group[-1].weight.grad if group is network.gates else group.weight.grad).all():
            raise ValueError("Invalid source gradient")
    network.zero_grad(set_to_none=True)
    print("SOURCE_SMOKE",READER,112,err,flush=True)
    start=monotonic()
    clean,noisy,hold=train_pairs(src)
    targets=tensor(clean[~hold])
    observations=tensor(noisy[~hold])
    if not torch.isfinite(observations).all() or len(targets)!=22800:
        raise ValueError("Invalid source examples")
    rng=torch.Generator(device="cuda").manual_seed(SEED)
    opt=torch.optim.AdamW(network.parameters(),lr=.00045,weight_decay=.0005)
    lr=torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.000012)
    accepted=0
    for i in range(1,STEPS+1):
        idx=torch.randint(len(targets),(28,),generator=rng,device="cuda")
        x=targets[idx]
        z=torch.cat((observations[idx[:-4]],x[-4:]))
        opt.zero_grad(set_to_none=True)
        loss,valid=distill(reader,project_iq,x,z,network,i%2==0)
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(network.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        lr.step()
        accepted+=valid
        if i%300==0 or i==1:
            print("FIT",i,float(loss.detach()),float(norm),accepted,flush=True)
    network.eval().requires_grad_(False)
    with (out/"final.pt").open("xb") as f:
        torch.save(network.state_dict(),f)
    save(out/"frozen.json",dict(reader=SAT,epoch=112,seed=READER,model_seed=SEED,steps=STEPS,
         U=22800,hold=2400,accepted=accepted,exposures=STEPS*28,target_reads=0,U_truth_reads=0,
         parameter_count=sum(p.numel() for p in network.parameters()),training_seconds=monotonic()-start))
    print("FROZEN",flush=True)
    return clean[hold],noisy[hold]


@torch.no_grad()
def classify(net,reader,exact,x):
    pred=[]
    for i in range(0,len(x),64):
        raw=tensor(x[i:i+64])
        outputs=torch.stack((raw,*net(raw)),1)
        if not torch.isfinite(outputs).all():
            raise ValueError("Nonfinite restored waveform")
        encoded=exact(outputs.flatten(0,1))
        logits=reader(encoded)[0]
        if not logits.isfinite().all() or logits.shape!=(len(raw)*4,10):
            raise ValueError("Invalid frozen predictions")
        ids=logits.argmax(1).view(len(raw),4)
        delta=(outputs-raw[:,None]).abs().square().mean(2)/raw.abs().square().mean(1,True).clamp_min(1e-16)
        pred.append(torch.cat((ids.float(),delta.sqrt()),1).cpu())
    return np.asarray(torch.cat(pred).tolist(),dtype=np.float32)


def freeze_check(project,out,rt):
    meta=read(out/"frozen.json")
    if (meta["reader"],meta["epoch"],meta["seed"],meta["steps"],meta["U_truth_reads"],meta["target_reads"])!=(SAT,112,READER,STEPS,0,0):
        raise ValueError("Incompatible frozen source")
    net=ChirpRecovery()
    net.load_state_dict(torch.load(out/"final.pt",map_location="cpu",weights_only=True))
    reader,exact,_=teacher(project,rt)
    return net.cuda().eval().requires_grad_(False),reader,exact


def evaluate(project,out,rt,net,reader,exact):
    # Only the prediction process sees a test handle.
    target=project/"releases"/"20261122-phase1-lora-full-aligned-data-r01-release"/"data"/"target"
    full.target_contract(target)
    cache=project/"runs"/api.DIRECT/"full_iq"
    if read(cache/"complete.json")!=dict(receivers=list(api.TARGET),views=list(views[1:]),per_rx=2000,truth_read=False):
        raise ValueError("Unmatched frozen target input")
    (out/"predictions").mkdir()
    names=[]
    for rx in api.TARGET:
        for scene in views:
            x=full.native(target,rx,2000) if scene=="clean" else np.load(cache/f"{rx}-{scene}.npy",mmap_mode="r",allow_pickle=False)
            if x.shape!=(2000,8192) or x.dtype!=np.complex64:
                raise ValueError("Invalid test packet shape")
            rows=classify(net,reader,exact,x)
            name=f"{rx}__{scene}.npy"
            with (out/"predictions"/name).open("xb") as f:
                np.save(f,rows,allow_pickle=False)
            names.append(name)
        print("RECEIVER_FROZEN",rx,len(names),flush=True)
    save(out/"complete.json",dict(names=names,arms=ARMS,truth_read=False,protocol="lora_full_packets_v1",reader=READER,epoch=112))
    print("PREDICTIONS_FROZEN",len(names),flush=True)


if __name__=="__main__":
    import os
    base,root=map(Path,sys.argv[1:3])
    ctx=bind(base)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    if sys.argv[3]=="fit":
        x,y=run_source(base,root,ctx)
        modules=freeze_check(base,root,ctx)
        facts=classify(*modules,x)
        changed=classify(*modules,y)
        labels=facts[:,:1]
        save(root/"source.json",dict(clean=(facts[:,:4]==labels).sum(0).tolist(),
             practical=(changed[:,:4]==labels).sum(0).tolist(),n=len(y),arms=ARMS))
        print("HELD_SOURCE",read(root/"source.json"),flush=True)
        os.execv(sys.executable,[sys.executable,"-Bu",__file__,str(base),str(root),"predict"])
    elif sys.argv[3]=="predict":
        evaluate(base,root,ctx,*freeze_check(base,root,ctx))
    else:
        raise ValueError("Unknown stage")
