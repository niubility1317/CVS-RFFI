"""Counterfactual 3 x 3 repairs with a frozen teacher and five source receiver folds."""
import sys
import time
import numpy as np
import torch
from torch.nn import functional as F

import bindings as b
import efficient_run as clean
from action_surface import (ARMS,Surface,SurfaceInverse,chart,grid,move,
                            normalized_cost,per_band,objective)
from band_space import spectral,waveform
from band_space_data import alignment,SEED as DRAW_SEED
from export_unified_g import native_model
from fit import policy,export,load
from frozen_guide_run import FrozenStudy
from hard_draws import read_hard
from iq_inverse import delay,power
from many import extra_bank
from measure_run import predict_native
from packet_metric_run import RUN as PARENT
from path_n5_run import load_trace
from refine_run import training_bank
from risk_field_run import SHARDS,draw_ids,load_order,entry,energy,clip_folds

RUN="20261217-phase1-iq-action-surface-wisig-lora-m16-r68"
SEED=2026121829
STEPS=1200


def metadata(side,key):
    if side not in b.SIDES or key not in ARMS:
        raise ValueError("Unsupported response surface")
    i=ARMS.index(key)
    return dict(side=side,stage=key,teacher=bool(i%2),tied=i<2,local=i>=4,robust=i>=6,
                steps=STEPS,base_steps=0,seed=SEED,draw_seed=DRAW_SEED,
                source=(b.RUNS/b.RX_RUN/side if side=="wisig" else b.LEGACY_PARENT/side).as_posix(),
                parent=entry(side).as_posix(),reader_seed=clean.reader_seed(side),
                U_label_reads=0,target_reads=0,labelled_identity_updates=False,
                g_updated=True,f_updated=False,student_to_g=False,
                feedback_steps=0,pseudo_accepted=0,pseudo_exposure=0)


def identity_cost(logits,h,teacher,h0):
    conf,idx=teacher.softmax(1).max(1)
    kl=F.kl_div(logits.log_softmax(-1),teacher.softmax(-1)[:,None].expand_as(logits),
                reduction="none").sum(-1).clamp_min(0.)
    feature=(1-F.cosine_similarity(h,h0[:,None],dim=-1)).clamp_min(0.)
    switch=(logits.argmax(-1)!=idx[:,None]).float()
    distance=kl+.6*feature+.35*switch
    return conf[:,None]*normalized_cost(distance,.025)


def risks(side,a,frame,x,added,teacher,h0,read,effect=None):
    goal=spectral(alignment(side,a,x))
    choices=grid().to(x.device)
    # Nine full-packet counterfactuals. The teacher has no per-band TX label.
    estimates=torch.stack([move(frame,p.view(1,1,2)) for p in choices],1)
    errors=power(estimates-goal[:,None]).mean((2,4)).transpose(1,2)
    scale=power(goal).mean((1,3)).unsqueeze(-1)
    local=normalized_cost(errors,.004*scale+.00001)
    whole=normalized_cost(errors.mean(1,True),.004*scale.mean(1,True)+.00001)
    worse=(errors[...,-1:]>errors[...,:1]+.001*scale).float()
    z=waveform(estimates.flatten(0,1))
    pred,h=[torch.cat(q).view(len(x),9,-1) for q in
            zip(*(read(v) for v in z.split(48)),strict=True)]
    identity=identity_cost(pred,h,teacher,h0)[:,None]
    noise=per_band(spectral(added)).clamp_min(1.e-8).log().unsqueeze(-1)/6.
    result=local,whole,identity,noise,worse
    return result if effect is None else (*result,effect(pred,teacher))


@torch.no_grad()
def prepare(side,index,smoke=False,*,run_id=RUN,select=draw_ids,draw_seed=DRAW_SEED,
            augment=None,effect=None):
    src=b.source_parent(side)
    bank=training_bank(side,src)
    extra=extra_bank(side,len(bank))
    mates=np.load(src/"mate.npy",allow_pickle=False)
    nl=b.ROLES[side][0]
    groups,levels=load_order(side,src,mates,nl)
    ids=select(groups,mates,nl,draw_seed)[index].flatten()
    trace=load_trace(side,len(bank))
    hard,htags=read_hard(side,src,len(bank))
    model=native_model(side,"PM0",b.RUNS/PARENT).cuda()
    ref,exact,_=b.get_reader(side)
    guard=FrozenStudy("FG04")
    guard.begin_reader(ref)
    _,teacher,h0=clean.read_cache(side,b.RUNS/clean.RUN/side)
    def read(z):
        return b.forward(ref,exact(z),side)
    gen=torch.Generator(device="cuda").manual_seed(draw_seed+index+1)
    chunk=10 if side=="lora" else 40
    out=[]
    for start in range(0,len(ids),chunk):
        pos=ids[start:start+chunk]
        x=b.tensor(bank[pos,0])
        seq=torch.tensor(pos.tolist(),device="cuda",dtype=torch.long)
        for k in range(19):
            if k<12:
                slot,kind=divmod(k,2)
                values=bank[pos,1+2*kind:3+2*kind] if slot==0 else extra[pos,slot-1,kind]
                marks=trace[pos,slot,kind,:,11:13]
            elif k<18:
                values=hard[pos,k-12]
                marks=htags[pos,k-12,:,11:13]
            if k==18:
                obs=[(24,x)]
                s=x
            else:
                y,s=b.tensor(values[:,0]),b.tensor(values[:,1])
                tags=torch.frombuffer(bytearray(marks.tobytes()),dtype=torch.float32).reshape(marks.shape).cuda()
                torch.testing.assert_close(torch.stack((energy(s),energy(y-s)),2),tags,rtol=2.e-5,atol=2.e-6)
                obs=[(k,y)]
                if k<6:
                    eps=torch.randn(s.shape,dtype=s.dtype,device=s.device,generator=gen)
                    obs.append((18+k,s+eps*power(y-s).mean(1,True).sqrt()))
            for code,current in obs:
                a,z,frame,features=chart(model,current)
                noise=current-s
                if side=="wisig" and code!=24:
                    noise=delay(noise,-24)
                labels=risks(side,a,frame,x,noise,teacher[seq],h0[seq],read,effect)
                if augment is not None:
                    features=augment(frame,features)
                if smoke:
                    for i,expected in ((0,a),(-1,z)):
                        w=waveform(move(frame,grid()[i].cuda().view(1,1,2)))
                        torch.testing.assert_close(w,expected,rtol=2.e-4,atol=4.e-5)
                    net=SurfaceInverse("QS7",b.N[side],model).cuda().eval()
                    value=net(current)
                    torch.testing.assert_close(value[:1],net(current[:1]),rtol=2.e-4,atol=5.e-5)
                    if not (value.isfinite().all() and read(value)[0].isfinite().all()
                            and all(t.isfinite().all() for t in labels)):
                        raise ValueError("Nonfinite calibration")
                    guard.end_reader(ref)
                    print("REAL_CHECKPOINT_NO_QUERY_PASS",side,flush=True)
                    return
                if k<12:
                    scene=torch.tensor(((levels[pos]+slot)%3+3*kind).tolist(),device=x.device)
                else:
                    scene=torch.full_like(seq,-1 if k==18 else (2 if k<14 else 5))
                meta=torch.stack((seq,torch.full_like(seq,start//40),torch.full_like(seq,code),scene),1)
                out.append([v.cpu() for v in (features,*labels,meta)])
        print("SURFACES",side,index,start+chunk,200,flush=True)
    guard.end_reader(ref)
    data=[torch.cat(q) for q in zip(*out,strict=True)]
    if not all(v.isfinite().all() for v in data):
        raise ValueError("Invalid counterfactual cost")
    with (b.RUNS/run_id/side/f"shard{index}.pt").open("xb") as f:
        torch.save(dict(side=side,index=index,source=src.as_posix(),seed=draw_seed,
                        parent=entry(side).as_posix(),data=data),f)


def coverage(side,meta):
    ids,rx,cond,scene=meta.unbind(1)
    if (len(ids)!=20000 or cond.min()<0 or cond.max()>24 or
        torch.unique(ids*25+cond).numel()!=20000 or not torch.equal(
            torch.bincount(rx),torch.full((5,),4000,dtype=torch.long))):
        raise ValueError("Receiver quota or observation collision")
    result={}
    for name,keep,n in (("L",ids<b.ROLES[side][0],200),("U",ids>=b.ROLES[side][0],600)):
        if len(ids[keep].unique())!=n or len(ids[keep])!=n*25:
            raise ValueError("Physical packet count")
        scenes=torch.bincount(scene[keep]+1,minlength=7).tolist()
        if scenes!=[n*t for t in (1,3,3,5,3,3,7)]:
            raise ValueError("Incorrect scene quotas")
        result[name]=dict(packets=n,corrupt=sum(scenes[1:])*6,clean=scenes[0]*6,unique=sum(scenes[1:]),
                        min_views=24,scenes=[6*t for t in scenes[1:]],new_unique=n*6,noise_twins=n*6*6)
    return result


def train(side,key,out):
    bundle=[]
    meta=metadata(side,key)
    for i in range(SHARDS):
        v=torch.load(out.parent/f"shard{i}.pt",map_location="cpu",weights_only=True)
        if (v["side"],v["source"],v["seed"],v["parent"],v["index"])!=(
            side,meta["source"],DRAW_SEED,meta["parent"],i):
            raise ValueError("Wrong counterfactual bank")
        bundle.append(v["data"])
    features,*labels,info=[torch.cat(t) for t in zip(*bundle,strict=True)]
    counts=coverage(side,info)
    rx=info[:,1].cuda()
    features=features.cuda()
    labels=[x.cuda() for x in labels]
    torch.manual_seed(SEED)
    net=Surface(key).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.001,fused=True)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.00005)
    groups=[(rx==j).nonzero().flatten() for j in range(5)]
    step=0
    start=time.monotonic()
    for epoch in range(6):
        order=torch.stack([g[torch.randperm(len(g),device="cuda")] for g in groups],1)
        for batch in order.split(20):
            step+=1
            ix=batch.flatten()
            opt.zero_grad(set_to_none=True)
            result=net(features[ix])
            loss=objective(net,result,[u[ix] for u in labels],rx[ix])
            if not loss.isfinite():
                raise FloatingPointError("Invalid risk fit")
            loss.backward()
            clip_folds(net)
            opt.step()
            sched.step()
            if step in (1,10,STEPS) or step%200==0:
                print("FIT",side,key,step,STEPS,float(loss.detach()),round(time.monotonic()-start,1),
                      "epoch",epoch+1,flush=True)
    if step!=STEPS:
        raise ValueError("Wrong calibration step count")
    fitting_seconds=time.monotonic()-start
    model=SurfaceInverse(key,b.N[side],native_model(side,"PM0",b.RUNS/PARENT))
    model.surface.load_state_dict(net.cpu().state_dict())
    b.save(out/"coverage.json",counts)
    export(out/"final.pt",model)
    b.save(out/"frozen.json",dict(meta,params=sum(p.numel() for p in model.parameters()),
           trainable=sum(p.numel() for p in net.parameters()),peak_MiB=torch.cuda.max_memory_allocated()//2**20,
           seconds=fitting_seconds))
    print("FROZEN",side,key,flush=True)


def run(stage,side,key=None):
    if side not in b.SIDES:
        raise ValueError("Invalid side")
    if stage=="smoke":
        return prepare(side,0,True)
    if stage in [f"shard{j}" for j in range(SHARDS)]:
        return prepare(side,int(stage[-1]))
    meta=metadata(side,key)
    out=b.RUNS/RUN/side/key
    if stage=="train":
        train(side,key,out)
    elif stage=="predict":
        actual=b.read(out/"frozen.json")
        if any(k not in actual or actual[k]!=v for k,v in meta.items()):
            raise ValueError("Wrong counterfactual checkpoint")
        net=load(out/"final.pt",SurfaceInverse(key,b.N[side])).eval().requires_grad_(False).cuda()
        predict_native(side,key,out,net)
    elif stage=="score" and side=="wisig":
        from score import score
        score(out,side,key)
    else:
        raise ValueError("Unsupported stage or truth access")


if __name__=="__main__":
    policy()
    if sys.argv[2]=="wisig":
        import rx_run
        rx_run.bind()
    run(*sys.argv[1:])
