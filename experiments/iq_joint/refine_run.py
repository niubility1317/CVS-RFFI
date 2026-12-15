"""A within-domain continuation. No other run's target predictions are opened."""
import sys
import time
import torch
import numpy as np
from torch.nn import functional as F
import bindings as b
import measurement
import refinement
from refinement import Refined, operator_loss
from fit import export, load, policy, guide, sample_pairs
from iq_inverse import power
from measure_run import predict_native, validate_source
from predict import decide


def parent(side,recipe=None):
    if hasattr(recipe,"parent"):
        return recipe.parent(side)
    src=b.source_parent(side)
    corrected=b.PARENT==b.RUNS/b.RX_RUN
    key="RX3" if corrected else "S3"
    folder=src/key if corrected else b.RUNS/measurement.RUN/side/key
    meta=b.read(folder/"frozen.json")
    validate_source(side,key,meta)
    if (meta["teacher"] is not True or meta["reader_seed"]!=
            {"wisig":2026092701,"lora":2026092702}[side] or meta["source"]!=str(src)):
        raise ValueError("Expected the within-domain S3 teacher lineage")
    return src,folder


def training_bank(side,src):
    bank=np.load(src/"pairs.npy",mmap_mode="r",allow_pickle=False)
    nL,nU=b.ROLES[side]
    meta=b.read(src/"pairs.json")
    if (meta["side"],meta["L"],meta["U"],meta["seed"],meta["target_reads"],meta["U_label_reads"])!=(
            side,nL,nU-300,b.SEED,0,0) or bank.shape!=(nL+nU-300,5,b.N[side]):
        raise ValueError("Unexpected continuation data")
    return bank


def init(side,arm,recipe,bank=None):
    torch.manual_seed(recipe.SEED)
    src,origin=parent(side,recipe)
    if hasattr(recipe,"init_net"):
        return recipe.init_net(arm,origin).cuda()
    net=recipe.model(arm)
    load(origin/"final.pt",net.base)
    if hasattr(net,"prepare_source"):
        net.prepare_source(src,side,training_bank(side,src) if bank is None else bank)
    return net.cuda()


def loss_step(net,arm,ref,project,x,y,s,offset,side):
    z,s_hat,logits,h=net(y,aux=True)
    value=measurement.physical_loss(z,s_hat,logits,y,x,s,offset)
    if h is not None:
        value=value+.25*operator_loss(h,x,s,offset)
    with torch.no_grad():
        ground=project(x)
        t,h0=b.forward(ref,ground,side)
        conf,label=t.softmax(1).max(1)
    features=project(z)
    pred,h1=b.forward(ref,features,side)
    keep=conf>=.95
    value=value+.26*guide(pred,h1,t,h0)+.08*(
        F.cross_entropy(pred,label,reduction="none")*keep).mean()+.10*F.smooth_l1_loss(features,ground)
    if arm in ("S6","S8"):
        # Guide denoising in its *own* time/phase frame before any timing correction.
        with torch.no_grad():
            measured=project(s)
            st,sh=b.forward(ref,measured,side)
        approx=project(s_hat)
        t2,h2=b.forward(ref,approx,side)
        value=value+.15*guide(t2,h2,st,sh)+.12*F.smooth_l1_loss(approx,measured)
    return value,keep


def smoke(side,recipe):
    ref,exact,project=b.get_reader(side)
    src=parent(side,recipe)[0]
    if hasattr(recipe,"calibrate"):
        recipe.calibrate(side,ref,exact,project,training_bank(side,src))
    if hasattr(recipe,"sample"):
        _,x,y,s,offset=recipe.sample(training_bank(side,src),np.load(src/"mate.npy",allow_pickle=False),
            b.ROLES[side][0],np.random.default_rng(recipe.SEED),8,side)
    else:
        raw=np.load(src/"R0"/(b.VIEWS[1]+".npy"),allow_pickle=False,mmap_mode="r")
        y,s=b.tensor(raw[:4,0]),b.tensor(raw[:4,1])
        x=b.tensor(b.roles(side,"U_s")[0][b.held_ids(side)[:4]])
        x=x/power(x).mean(1,True).sqrt()
        offset=torch.full((4,),int(side=="wisig"),device="cuda",dtype=torch.long)
    arm=recipe.ARMS[-1]
    net=init(side,arm,recipe)
    val,_=recipe.loss(net,arm,ref,project,x,y,s,offset,side)
    val.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
    with torch.no_grad():
        if not val.isfinite() or decide(ref,exact(net(y)),side).shape!=(len(y),):
            raise ValueError("Bad real source pass")
    print("REAL_CHECKPOINT_NO_QUERY_PASS",side,"S3-parent",float(val.detach()),flush=True)


def train(side,arm,out,recipe):
    SEED,STEPS=recipe.SEED,recipe.STEPS
    src,origin=parent(side,recipe)
    bank=training_bank(side,src)
    nL,_=b.ROLES[side]
    mates=np.load(src/"mate.npy",allow_pickle=False)
    ref,_,project=b.get_reader(side)
    if (mates.shape!=(len(bank),) or not np.array_equal(mates[mates],np.arange(len(bank)))
            or np.any(mates[:nL]>=nL)):
        raise ValueError("Mismatched paired physical groups")
    net=init(side,arm,recipe,bank)
    params=net.optimizer_groups() if hasattr(net,"optimizer_groups") else net.parameters()
    graph=getattr(recipe,"graph",False)
    captured=None
    fused=getattr(recipe,"fused",graph)
    opt=torch.optim.AdamW(params,lr=.000065,weight_decay=.0005,**({"fused":True} if fused else {}))
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=3e-6)
    rng=np.random.default_rng(SEED)
    half=8 if side=="lora" else 48
    accepted=exposure=0
    sample=getattr(recipe,"sample",sample_pairs)
    resumed=0
    if hasattr(recipe,"resume"):
        from efficient_completion_run import recover
        resumed,accepted,exposure=getattr(recipe,"restore",recover)(recipe.resume,net,opt,sched,sample,side,arm,SEED,STEPS,src,origin,half)
    start=time.monotonic()
    for step in range(resumed+1,STEPS+1):
        if hasattr(recipe,"before_step"):
            recipe.before_step(net,step,STEPS)
        packet_ids,x,y,s,offset,*labels=sample(bank,mates,nL,rng,half,side)
        batch=(x,y,s,offset,*labels)
        if getattr(recipe,"with_ids",False):
            batch+=(torch.tensor(packet_ids.tolist(),device=y.device,dtype=torch.long),)
        if graph:
            if captured is None:
                from capture_step import CapturedStep
                def objective(*values):
                    return recipe.loss(net,arm,ref,project,*values,side)
                captured=CapturedStep(net,objective,batch)
            loss,norm,keep=captured(batch)
        else:
            opt.zero_grad(set_to_none=True)
            loss,keep=recipe.loss(net,arm,ref,project,*batch,side)
            if not loss.isfinite():
                raise FloatingPointError("Nonfinite training loss")
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        sched.step()
        accepted+=recipe.exposures*int(keep.view(2,half)[:,half//4:].sum().item())
        exposure+=recipe.exposures*2*(half-half//4)
        interval=getattr(recipe,"backup_every",0)
        if interval and step%interval==0 and step<STEPS:
            with (out/f"recovery-{step}.pt").open("xb") as backup:
                torch.save(dict(model=net.state_dict(),optimizer=opt.state_dict(),schedule=sched.state_dict(),
                                step=step,side=side,arm=arm,seed=SEED,source=str(src),parent=str(origin),
                                accepted=accepted,exposure=exposure,cuda_rng=torch.cuda.get_rng_state()),backup)
        if step in (1,10) or step%400==0:
            print("FIT",side,arm,step,STEPS,float(loss.detach()),float(norm),
                  round(time.monotonic()-start,1),accepted,exposure,flush=True)
    if hasattr(sample,"coverage"):
        coverage=sample.coverage()
        if hasattr(sample,"validate_coverage"):
            sample.validate_coverage(coverage)
        elif STEPS>4000 and any(v["full"]!=v["packets"] for v in coverage.values()):
            raise RuntimeError("Incomplete scheduled exposure")
        b.save(out/"coverage.json",coverage)
    export(out/"final.pt",net)
    b.save(out/"frozen.json",dict(side=side,stage=arm,steps=STEPS,seed=SEED,base_steps=getattr(recipe,"base_steps",measurement.STEPS),
        captured_backward=graph,fused_adamw=fused,resumed_step=resumed,
        recovery_counts=net.diagnostics() if hasattr(net,"diagnostics") else None,
        params=sum(p.numel() for p in net.parameters()),peak_MiB=torch.cuda.max_memory_allocated()//2**20,
        seconds=time.monotonic()-start,source=str(src),parent=str(origin),teacher=True,
        reader_seed=2026092701 if side=="wisig" else 2026092702,pseudo_accepted=accepted,
        pseudo_exposure=exposure,views_per_pair=recipe.exposures,U_label_reads=0,target_reads=0,initialization=getattr(recipe,"initialization","same-domain S3")))
    print("FROZEN",side,arm,flush=True)


def predict(side,arm,out,recipe):
    src,origin=parent(side,recipe)
    m=b.read(out/"frozen.json")
    if (m["side"],m["stage"],m["seed"],m["steps"],m["source"],m["parent"],
        m["target_reads"],m["U_label_reads"])!=(side,arm,recipe.SEED,recipe.STEPS,str(src),str(origin),0,0):
        raise ValueError("Wrong continuation checkpoint")
    net=load(out/"final.pt",recipe.model(arm)).cuda().eval().requires_grad_(False)
    predict_native(side,arm,out,net)


def main(recipe):
    policy()
    action,side=sys.argv[1:3]
    if side not in b.SIDES:
        raise ValueError(side)
    if action=="smoke":
        smoke(side,recipe)
    else:
        arm=sys.argv[3]
        if arm not in recipe.ARMS:
            raise ValueError(arm)
        out=b.RUNS/recipe.RUN/side/arm
        if action=="train":
            train(side,arm,out,recipe)
        elif action=="predict":
            predict(side,arm,out,recipe)
        elif action=="score" and side=="wisig":
            from score import score
            score(out,side,arm)
        else:
            raise ValueError(action)


if __name__=="__main__":
    from types import SimpleNamespace
    main(SimpleNamespace(RUN=refinement.RUN,ARMS=refinement.ARMS,SEED=refinement.SEED,
                         STEPS=refinement.STEPS,model=Refined,loss=loss_step,exposures=1))
