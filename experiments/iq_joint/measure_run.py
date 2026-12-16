"""Train and score each native measurement variant in a separate process."""
import sys
import time
import numpy as np
import torch
from torch.nn import functional as F
import bindings as b
from panel import SCREEN_ARMS, PANEL, CORRECTIONS
from fit import policy, load, export, guide, sample_pairs
from predict import decide
from replication import FAMILY
from paired_spectral import FAMILY as SPECTRAL_FAMILY
from iq_inverse import power
from measurement import RUN, ARMS, SEED, STEPS, NativeMeasurement, physical_loss

ROOT=b.RUNS/RUN


def train(side,arm,out,*,seed=SEED,stage=None,sampler=sample_pairs):
    src=b.source_parent(side)
    meta=b.read(src/"pairs.json")
    nL,nU=b.ROLES[side]
    bank=np.load(src/"pairs.npy",mmap_mode="r",allow_pickle=False)
    mates=np.load(src/"mate.npy",allow_pickle=False)
    if (meta["side"],meta["L"],meta["U"],meta["seed"],meta["target_reads"],meta["U_label_reads"])!=(
            side,nL,nU-300,b.SEED,0,0) or bank.shape!=(nL+nU-300,5,b.N[side]):
        raise ValueError("Mismatched measurement training data")
    if (mates.shape!=(len(bank),) or not np.array_equal(mates[mates],np.arange(len(bank)))
            or np.any(mates[:nL]>=nL)):
        raise ValueError("Mismatched paired physical groups")
    supervised=arm!="S4"
    if supervised:
        ref,_,project=b.get_reader(side)
    torch.manual_seed(seed)
    net=NativeMeasurement(arm).cuda()
    optimizer=torch.optim.AdamW(net.parameters(),lr=.00032,weight_decay=.0005)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,STEPS,eta_min=.000008)
    rng=np.random.default_rng(seed)
    half=8 if side=="lora" else 48
    start=time.monotonic()
    accepted=exposure=0
    for step in range(1,STEPS+1):
        _,x,y,s,offset=sampler(bank,mates,nL,rng,half,side)
        optimizer.zero_grad(set_to_none=True)
        z,clean_rx,logits=net(y,aux=True)
        loss=physical_loss(z,clean_rx,logits,y,x,s,offset)
        if supervised:
            with torch.no_grad():
                t0=project(x)
                teacher,h0=b.forward(ref,t0,side)
                conf,label=teacher.softmax(1).max(1)
            features=project(z)
            pred,h=b.forward(ref,features,side)
            keep=conf>=.95
            hard=(F.cross_entropy(pred,label,reduction="none")*keep).mean()
            loss=loss+.26*guide(pred,h,teacher,h0)+.08*hard+.10*F.smooth_l1_loss(features,t0)
            accepted+=int(keep.view(2,half)[:,half//4:].sum().item())
            exposure+=2*(half-half//4)
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        optimizer.step()
        schedule.step()
        if step in (1,10) or step%300==0:
            print("FIT",side,arm,step,STEPS,"loss",float(loss.detach()),"grad",float(norm),
                  "sec",round(time.monotonic()-start,1),"U",accepted,exposure,flush=True)
    if hasattr(sampler,"coverage"):
        b.save(out/"coverage.json",sampler.coverage())
    export(out/"final.pt",net)
    b.save(out/"frozen.json",dict(side=side,stage=stage or arm,steps=STEPS,seed=seed,
        params=sum(p.numel() for p in net.parameters()),peak_MiB=torch.cuda.max_memory_allocated()//2**20,
        seconds=time.monotonic()-start,source=str(src),teacher=supervised,
        reader_seed=(2026092701 if side=="wisig" else 2026092702) if supervised else None,
        pseudo_accepted=accepted,pseudo_exposure=exposure,U_label_reads=0,target_reads=0,
        parent=None,initialization="scratch"))
    print("FROZEN",side,arm,flush=True)


def validate_source(side,arm,meta,*,seed=SEED):
    if (meta["side"],meta["stage"],meta["source"],meta["steps"],meta["seed"],
        meta["target_reads"],meta["U_label_reads"],meta["initialization"])!=(
            side,arm,str(b.PARENT/side),STEPS,seed,0,0,"scratch"):
        raise ValueError("Mismatched frozen measurement row")


@torch.no_grad()
def held(side,arm,out,net,ref,exact):
    folder=b.source_parent(side)/"R0"
    x=b.tensor(b.roles(side,"U_s")[0][b.held_ids(side)])
    x=x/power(x).mean(1,True).sqrt()
    arm=FAMILY.get(arm,SPECTRAL_FAMILY.get(arm,arm))
    if arm in ("RX3","RX4"):
        arm="S"+arm[-1]
    if arm=="G0":
        arm="S3"
    spectral=arm not in CORRECTIONS and arm in ("J1","J2","J3","J4","M1","M2","M3","M4","N1","N2","N3","N4","N5",*SCREEN_ARMS)
    track=spectral or arm in ("E1","E2","E3","E4","K1","K2","K3","K4")
    if track:
        from intervention import transition_summary, block_summary
        decisions={k:[] for k in ("raw","full","primary","secondary","context")}
        changes={k:[] for k in ("primary","secondary")}
        arm="C3"
    modes=["raw","full","spectrum"]
    if arm!="S1":
        modes.append("fir")
    if arm not in ("S1","S2"):
        modes.append("time")
    if arm in ("S7","S8"):
        modes.append("inverse")
    if arm in ("T2","T4"):
        modes.append("noise")
    if arm in ("P2","P4","A1","A2","A3","A4","B1","B2","B3","B4","C1","C2","C3","C4"):
        modes.append("repeat")
    if arm in ("A3","A4","B1","B2","B3","B4","C1","C2","C3","C4"):
        modes.append("context")
    if arm in ("C1","C2","C3","C4"):
        modes.extend(("primary","secondary"))
    if spectral:
        modes.append("spectral")
    if getattr(net,"path",None) is not None:
        modes.append("path")
        if hasattr(net.path,"actions"):
            modes.extend(("actions","rank"))
            if hasattr(net.path,"transfer"):
                modes.append("transfer")
            if hasattr(net.path,"joint"):
                modes.append("joint")
    if arm in CORRECTIONS:
        modes=["raw","full","calibration"]
    if hasattr(net,"source_omissions"):
        modes=net.source_omissions()
        track=False
    summaries={}
    for view in b.VIEWS[1:]:
        obs=np.load(folder/(view+".npy"),mmap_mode="r",allow_pickle=False)
        cols=2 if b.PARENT==b.RUNS/b.RX_RUN else 4
        if obs.shape!=(len(x),cols,b.N[side]):
            raise ValueError("Unexpected held data")
        totals=np.zeros((len(modes),5),dtype=float)
        for i in range(0,len(x),24):
            clean=x[i:i+24]
            raw,signal=b.tensor(obs[i:i+24,0]),b.tensor(obs[i:i+24,1])
            ids=decide(ref,exact(clean),side)
            original=decide(ref,exact(raw),side)==ids
            for j,mode in enumerate(modes):
                z=raw if mode=="raw" else net(raw,omit=mode)
                match=original if mode=="raw" else decide(ref,exact(z),side)==ids
                if track and mode in decisions:
                    decisions[mode].append(match)
                    if mode in ("full","primary","secondary"):
                        target=clean if side=="wisig" else signal
                        error=power(z-target).reshape(len(z),-1,16).mean(2)
                        if mode=="full":
                            full_error=error
                        else:
                            changes[mode].append((error-full_error).sign().to(torch.int8))
                totals[j,0]+=match.sum().item()
                totals[j,3]+=(~original & match).sum().item()
                totals[j,4]+=(original & ~match).sum().item()
                totals[j,1]+=power(z-clean).mean(1).sum().item()
                totals[j,2]+=power(z-signal).mean(1).sum().item()
        summaries[view]={k:dict(agree=int(t[0]),nmse_x=t[1]/len(x),mse_rx=t[2]/len(x),
                                  recovered_agreement=int(t[3]),lost_agreement=int(t[4]))
                         for k,t in zip(modes,totals)}
        print("HELD",side,arm,view,summaries[view]["full"],flush=True)
    report=dict(n=len(x),views=summaries,metric="held source U agreement",
                ablation="other than raw/full, key names the omitted operation")
    if track:
        masks={k:torch.cat(v).reshape(len(summaries),len(x)) for k,v in decisions.items()}
        report["transitions"]=transition_summary(masks)
        report["blocks"]={k:block_summary(torch.cat(v).reshape(len(summaries),len(x),-1))
                          for k,v in changes.items()}
    b.save(out/"ablation.json",report)


@torch.no_grad()
def predict(side,arm,out):
    validate_source(side,arm,b.read(out/"frozen.json"))
    net=load(out/"final.pt",NativeMeasurement(arm)).cuda().eval().requires_grad_(False)
    predict_native(side,arm,out,net)


@torch.no_grad()
def predict_native(side,arm,out,net,*,reader_path=None,cross=None):
    from predict import modes
    from fit import fine_reader
    ref,exact,_=b.get_reader(side)
    tuned = None if reader_path is None else load(reader_path,fine_reader(ref,side)).requires_grad_(False)
    if (cross is not None)!=("old_student_g" in modes(arm)) or (cross is not None and tuned is None):
        raise ValueError("Incomplete crossed readouts")
    held(side,arm,out,net,ref,exact)
    start=time.monotonic()
    values={}
    batch=32 if side=="lora" else 256
    screen = arm in SCREEN_ARMS
    for group,view,x,ids in b.observed(side,panel=screen):
        rows=[]
        for i in range(0,len(x),batch):
            y=b.tensor(x[i:i+batch])
            z=net(y)
            if not torch.isfinite(z).all():
                raise FloatingPointError("Non-finite restored packet")
            inputs=exact(torch.cat((y,z)))
            predictions=list(decide(ref,inputs,side).chunk(2))
            if tuned is not None:
                predictions.extend(decide(tuned,inputs,side).chunk(2))
            if cross is not None:
                n5,old_student=cross
                original=n5(y)
                if not torch.isfinite(original).all():
                    raise FloatingPointError("Non-finite parent restoration")
                predictions.append(decide(old_student,inputs[len(y):],side))
                predictions.append(decide(tuned,exact(original),side))
            edit=(power(z-y).mean(1)/power(y).mean(1).clamp_min(1e-18)).sqrt()
            rows.append(np.asarray(torch.stack([*predictions,edit],1).cpu().tolist(),dtype=np.float32))
        values[group+"__"+view]=np.concatenate(rows)
        if ids is not None and view=="clean":
            values[group+"__ids"]=ids
        print("PREDICT",side,arm,group,view,len(x),round(time.monotonic()-start,1),flush=True)
    with (out/"predictions.npz").open("xb") as f:
        np.savez_compressed(f,**values)
    b.save(out/"complete.json",dict(side=side,arm=arm,views=list(b.VIEWS),
            modes=modes(arm),truth_read=False,seconds=time.monotonic()-start,
            panel=PANEL if screen else None))
    print("PREDICTIONS_FROZEN",side,arm,flush=True)


def smoke(side):
    ref,exact,project=b.get_reader(side)
    sample=b.tensor(b.roles(side,"U_s")[0][b.held_ids(side)[:4]])
    sample=sample/power(sample).mean(1,True).sqrt()
    net=NativeMeasurement("S3").cuda()
    z,rx,logits=net(sample,aux=True)
    with torch.no_grad():
        inputs=exact(sample)
        t,h0=b.forward(ref,inputs,side)
        if not (inputs-project(sample)).abs().mean().item()<.002:
            raise ValueError("Reader input mismatch")
    pred,h=b.forward(ref,project(z),side)
    loss=guide(pred,h,t,h0)+physical_loss(z,rx,logits,sample,sample,sample,
                                        torch.zeros(len(z),device=z.device,dtype=torch.long))
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
    if not loss.isfinite() or not decide(ref,exact(z.detach()),side).shape==(4,):
        raise ValueError("Actual checkpoint smoke failed")
    print("REAL_CHECKPOINT_NO_QUERY_PASS",side,"measurement",float(loss.detach()),flush=True)


if __name__=="__main__":
    policy()
    if len(sys.argv)==3 and sys.argv[1]=="smoke":
        smoke(sys.argv[2])
        sys.exit(0)
    stage,side,arm=sys.argv[1:]
    if side not in b.SIDES or arm not in ARMS:
        raise ValueError((side,arm))
    out=ROOT/side/arm
    if stage=="train":
        train(side,arm,out)
    elif stage=="predict":
        predict(side,arm,out)
    elif stage=="score" and side=="wisig":
        from score import score
        score(out,side,arm)
    else:
        raise ValueError(stage)
