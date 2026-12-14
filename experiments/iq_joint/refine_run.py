"""A within-domain continuation. No other run's target predictions are opened."""
import sys
import time
import torch
import numpy as np
from torch.nn import functional as F
import bindings as b
import measurement
from refinement import RUN, ARMS, SEED, STEPS, Refined, operator_loss
from fit import export, load, policy, guide, sample_pairs
from iq_inverse import power
from measure_run import predict_native, validate_source
from predict import decide

ROOT=b.RUNS/RUN


def parent(side):
    src=b.source_parent(side)
    folder=b.RUNS/measurement.RUN/side/"S3"
    meta=b.read(folder/"frozen.json")
    validate_source(side,"S3",meta)
    if (meta["teacher"] is not True or meta["reader_seed"]!=
            {"wisig":2026092701,"lora":2026092702}[side] or meta["source"]!=str(src)):
        raise ValueError("Expected the within-domain S3 teacher lineage")
    return src,folder


def init(side,arm):
    torch.manual_seed(SEED)
    net=Refined(arm)
    _,origin=parent(side)
    load(origin/"final.pt",net.base)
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


def smoke(side):
    ref,exact,project=b.get_reader(side)
    raw=np.load(parent(side)[0]/"R0"/(b.VIEWS[1]+".npy"),allow_pickle=False,mmap_mode="r")
    y,s=b.tensor(raw[:4,0]),b.tensor(raw[:4,1])
    x=b.tensor(b.roles(side,"U_s")[0][b.held_ids(side)[:4]])
    x=x/power(x).mean(1,True).sqrt()
    net=init(side,"S8")
    val,_=loss_step(net,"S8",ref,project,x,y,s,torch.full((4,),int(side=="wisig"),
                    device="cuda",dtype=torch.long),side)
    val.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
    with torch.no_grad():
        if not val.isfinite() or decide(ref,exact(net(y)),side).shape!=(4,):
            raise ValueError("Bad real source pass")
    print("REAL_CHECKPOINT_NO_QUERY_PASS",side,"S3-parent",float(val.detach()),flush=True)


def train(side,arm,out):
    src,origin=parent(side)
    bank=np.load(src/"pairs.npy",mmap_mode="r",allow_pickle=False)
    mates=np.load(src/"mate.npy",allow_pickle=False)
    nL,nU=b.ROLES[side]
    meta=b.read(src/"pairs.json")
    if (meta["side"],meta["L"],meta["U"],meta["seed"],meta["target_reads"],meta["U_label_reads"])!=(
            side,nL,nU-300,b.SEED,0,0) or bank.shape!=(nL+nU-300,5,b.N[side]):
        raise ValueError("Unexpected continuation data")
    ref,_,project=b.get_reader(side)
    net=init(side,arm)
    opt=torch.optim.AdamW(net.parameters(),lr=.000065,weight_decay=.0005)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=3e-6)
    rng=np.random.default_rng(SEED)
    half=8 if side=="lora" else 48
    accepted=exposure=0
    start=time.monotonic()
    for step in range(1,STEPS+1):
        _,x,y,s,offset=sample_pairs(bank,mates,nL,rng,half,side)
        opt.zero_grad(set_to_none=True)
        loss,keep=loss_step(net,arm,ref,project,x,y,s,offset,side)
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        sched.step()
        accepted+=int(keep.view(2,half)[:,half//4:].sum().item())
        exposure+=2*(half-half//4)
        if step in (1,10) or step%400==0:
            print("FIT",side,arm,step,STEPS,float(loss.detach()),float(norm),
                  round(time.monotonic()-start,1),accepted,exposure,flush=True)
    export(out/"final.pt",net)
    b.save(out/"frozen.json",dict(side=side,stage=arm,steps=STEPS,seed=SEED,base_steps=measurement.STEPS,
        params=sum(p.numel() for p in net.parameters()),peak_MiB=torch.cuda.max_memory_allocated()//2**20,
        seconds=time.monotonic()-start,source=str(src),parent=str(origin),teacher=True,
        reader_seed=2026092701 if side=="wisig" else 2026092702,pseudo_accepted=accepted,
        pseudo_exposure=exposure,U_label_reads=0,target_reads=0,initialization="same-domain S3"))
    print("FROZEN",side,arm,flush=True)


def predict(side,arm,out):
    src,origin=parent(side)
    m=b.read(out/"frozen.json")
    if (m["side"],m["stage"],m["seed"],m["steps"],m["source"],m["parent"],
        m["target_reads"],m["U_label_reads"])!=(side,arm,SEED,STEPS,str(src),str(origin),0,0):
        raise ValueError("Wrong continuation checkpoint")
    net=load(out/"final.pt",Refined(arm)).cuda().eval().requires_grad_(False)
    predict_native(side,arm,out,net)


if __name__=="__main__":
    policy()
    action,side=sys.argv[1:3]
    if side not in b.SIDES:
        raise ValueError(side)
    if action=="smoke":
        smoke(side)
    else:
        arm=sys.argv[3]
        if arm not in ARMS:
            raise ValueError(arm)
        out=ROOT/side/arm
        if action=="train":
            train(side,arm,out)
        elif action=="predict":
            predict(side,arm,out)
        elif action=="score" and side=="wisig":
            from score import score
            score(out,side,arm)
        else:
            raise ValueError(action)
