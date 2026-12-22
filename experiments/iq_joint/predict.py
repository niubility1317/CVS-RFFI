"""Immutable native-packet predictions. Only fixed features are used for formal inference."""
import sys
import time
import numpy as np
import torch
from bindings import (ROOT, VIEWS, read, save, get_reader, tensor, forward, observed,
                      CONTINUE, CLASSES, held_ids, roles, ARMS, SEED, source_parent)
from iq_inverse import JointIQ, power
from fit import load, policy, fine_reader
from panel import SCREEN_ARMS, JOINT_ARMS, ACTION_TUNED, JOINT_REPEATS, ANCHOR_ARMS, ANCHOR_REPEATS, BRANCH_ARMS, STUDENT_ARMS, LOW_RANK_ARMS, LONG_REPLAY_ARMS, CENTERED_ARMS, CROSS_REPLAY_ARMS, NOISE_ACTION_ARMS, LOCAL_REPLAY_ARMS, LOCAL_SEED_G, LOCAL_SEED_F, MIXED_READER_ARMS, LOCAL_ANCHOR_ARMS
from replication import FAMILY
from paired_spectral import FAMILY as SPECTRAL_FAMILY


def modes(arm):
    if arm in ("BAG42-s2026092701", "BAG42-s2026092702", "BAG42-s2026092703"):
        return ["raw", "restored"]
    if arm in CROSS_REPLAY_ARMS+LOCAL_REPLAY_ARMS+LOCAL_SEED_G+MIXED_READER_ARMS+LOCAL_ANCHOR_ARMS:
        return ["raw","restored","tuned_raw","tuned_restored","old_student_g","new_student_n5"]
    if arm in LOCAL_SEED_F or arm in JOINT_ARMS or arm in ACTION_TUNED or arm in JOINT_REPEATS or arm in ANCHOR_ARMS+ANCHOR_REPEATS+BRANCH_ARMS+STUDENT_ARMS+LOW_RANK_ARMS+LONG_REPLAY_ARMS+CENTERED_ARMS+NOISE_ACTION_ARMS:
        return ["raw","restored","tuned_raw","tuned_restored"]
    arm=FAMILY.get(arm,SPECTRAL_FAMILY.get(arm,arm))
    if arm not in ARMS and arm not in ("S1","S2","S3","S4","S5","S6","S7","S8","T1","T2","T3","T4","P1","P2","P3","P4","A1","A2","A3","A4","B1","B2","B3","B4","C1","C2","C3","C4","E1","E2","E3","E4","K1","K2","K3","K4","J1","J2","J3","J4","M1","M2","M3","M4","N1","N2","N3","N4","N5",*SCREEN_ARMS):
        raise ValueError(arm)
    return ["raw","restored"] + (["joint_raw","joint_restored","matched_direct"] if arm=="R9" else [])


def check_frozen(meta,side,arm):
    if (meta["side"],meta["stage"],meta["steps"],meta["seed"],meta["target_reads"],
        meta["U_label_reads"],meta["parent"])!=(side,arm,CONTINUE,SEED,0,0,"base"):
        raise ValueError("Missing matching source-only freeze")


def decide(net,inputs,side):
    logits,_=forward(net,inputs,side)
    if logits.shape!=(len(inputs),CLASSES[side]) or not torch.isfinite(logits).all():
        raise ValueError("Invalid logits")
    return logits.argmax(1)


@torch.no_grad()
def ablate(net,ref,exact,side,out):
    # Same U diagnostic packets in every mask; these scores never select a checkpoint.
    x=roles(side,"U_s")[0][held_ids(side)]
    x=tensor(x)
    x=x/power(x).mean(1,True).sqrt()
    masks=["","H","N","D","HN","HD","ND","HND"]
    result={}
    held=source_parent(side)/"R0"
    for view in VIEWS[1:]:
        obs=np.load(held/(view+".npy"),mmap_mode="r",allow_pickle=False)
        totals=np.zeros((8,2),dtype=float)
        for start in range(0,len(x),24):
            clean=x[start:start+24]
            raw=tensor(obs[start:start+24,0])
            target=decide(ref,exact(clean),side)
            for j,mask in enumerate(masks):
                z=net(raw,mask) if mask else raw
                totals[j,0]+=(decide(ref,exact(z),side)==target).sum().item()
                totals[j,1]+=power(z-clean).mean(1).sum().item()
        result[view]={mask or "raw":dict(agree=int(row[0]),nmse=row[1]/len(x))
                      for mask,row in zip(masks,totals)}
        print("ABLATION",view,result[view]["HND"],flush=True)
    save(out/"ablation.json",dict(n=len(x),metric="held source U clean agreement and NMSE",views=result))


def run(side,arm):
    modes(arm)
    out=ROOT/side/arm
    weights=source_parent(side)/arm if side=="wisig" else out
    meta=read(weights/"frozen.json")
    check_frozen(meta,side,arm)
    if side=="wisig":
        save(out/"frozen.json",dict(meta,reused_from=str(weights)))
    ref,exact,_=get_reader(side)
    net=load(weights/"final.pt",JointIQ()).cuda().eval().requires_grad_(False)
    if arm=="R9":
        joint=load(weights/"joint.pt",fine_reader(ref,side)).requires_grad_(False)
        direct=load(weights/"direct.pt",fine_reader(ref,side)).requires_grad_(False)
    bs=32 if side=="lora" else 256
    start=time.monotonic()
    with torch.no_grad():
        if side=="wisig" and arm=="R3":
            save(out/"ablation.json",read(weights/"ablation.json"))
        else:
            ablate(net,ref,exact,side,out)
        values={}
        for group,view,x,ids in observed(side):
            rows=[]
            for i in range(0,len(x),bs):
                y=tensor(x[i:i+bs])
                z=net(y)
                if not torch.isfinite(z).all():
                    raise ValueError("Non-finite recovery")
                inputs=exact(torch.cat((y,z)))
                raw,fixed=decide(ref,inputs,side).chunk(2)
                row=[raw,fixed]
                if arm=="R9":
                    row.extend(decide(joint,inputs,side).chunk(2))
                    row.append(decide(direct,inputs[:len(y)],side))
                edit=(power(z-y).mean(1)/power(y).mean(1).clamp_min(1e-18)).sqrt()
                rows.append(np.asarray(torch.stack([*row,edit],1).cpu().tolist(),dtype=np.float32))
            values[group+"__"+view]=np.concatenate(rows)
            if ids is not None and view=="clean":
                values[group+"__ids"]=ids
            print("PREDICT",side,arm,group,view,len(x),round(time.monotonic()-start,1),flush=True)
    with (out/"predictions.npz").open("xb") as f:
        np.savez_compressed(f,**values)
    save(out/"complete.json",dict(side=side,arm=arm,views=list(VIEWS),modes=modes(arm),
                                 truth_read=False,seconds=time.monotonic()-start))
    print("PREDICTIONS_FROZEN",side,arm,flush=True)


if __name__=="__main__":
    policy()
    run(*sys.argv[1:])
