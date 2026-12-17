"""Aligned source training of waveform edits with the original frozen PAMF branches."""
import sys
import time
import numpy as np
import torch

import bindings as b
from action_surface_run import coverage,energy,load_order,load_trace,read_hard,training_bank,extra_bank,SHARDS
from band_space_data import alignment,SEED as OLD_DRAW
from export_unified_g import native_model
from fingerprint_preserve import ARMS,Editor,Recovery,FrozenReadout,design,feature_loss,physical,intervention
from fit import policy,export,load
from frozen_guide_run import FrozenStudy
from iq_inverse import power
from measure_run import predict_native
from packet_metric_run import subset
from repeated_benefit_run import EXTRA,extra_ids
from risk_field_run import draw_ids
from temporal_critic_run import RUN as TC,metadata as tc_metadata
from twin_residual_run import batch_order

RUN="20261217-phase1-iq-fingerprint-preserve-wisig-lora-m32-r78"
DRAW=2026122201
SEED=2026122202
STEPS=2400
EPOCHS=6


def metadata(side,key):
    if side not in b.SIDES:
        raise ValueError("Unknown dataset")
    idx=design(key)
    m=tc_metadata(side,"TC1")
    return dict(side=side,stage=key,teacher=idx!=0,objective=idx,steps=STEPS,base_steps=0,
                seed=SEED,draw_seed=DRAW,batch=50,epochs=EPOCHS,source=m["source"],
                bank=(b.RUNS/RUN/side).as_posix(),parent=(b.RUNS/TC/side/"TC1"/"final.pt").as_posix(),
                reader_seed=m["reader_seed"],U_label_reads=0,target_reads=0,
                labelled_identity_updates=False,g_updated=True,f_updated=False,student_to_g=False,
                feedback_steps=0,pseudo_accepted=0,pseudo_exposure=0)


def fresh(groups,mates,nl):
    occupied=np.r_[subset(nl,len(groups)),draw_ids(groups,mates,nl,OLD_DRAW).ravel(),
                   extra_ids(groups,mates,nl,EXTRA).ravel()]
    free=np.arange(len(mates))<mates
    free[occupied]=False
    free[mates[occupied]]=False
    rng=np.random.default_rng(DRAW)
    rows=[]
    for g in np.unique(groups):
        take=(groups==g)&free
        l=rng.choice(np.flatnonzero(take[:nl]),40,replace=False)
        u=nl+rng.choice(np.flatnonzero(take[nl:]),120,replace=False)
        rows.append(np.concatenate((l.reshape(4,-1),u.reshape(4,-1)),1))
    ids=np.stack(rows,1)
    if ids.shape!=(4,5,40) or np.intersect1d(ids,occupied).size:
        raise ValueError("Invalid source packet partition")
    return ids


def header(side,index):
    m=metadata(side,ARMS[0])
    return dict(side=side,index=index,source=m["source"],parent=m["parent"],seed=DRAW,
                reader_seed=m["reader_seed"])


def divergence(logits,target):
    return torch.nn.functional.kl_div(logits.log_softmax(1),target.softmax(1),reduction="none").sum(1)


def check_projection(reader,project,exact,anchor,teacher,features):
    # The direction is built on the differentiable path and evaluated by the original DSP.
    with torch.enable_grad():
        z=anchor.detach().requires_grad_(True)
        out=reader(project(z))
        exact0=reader(exact(z))[0].detach()
        delta=(exact0-out[0].detach()).abs()
        cos=torch.nn.functional.cosine_similarity
        objectives={"kl":divergence(out[0],teacher),
                    "sequence":1-cos(out[2][:,:,1],features[:,:,1],dim=2).mean(1),
                    "joint":1-cos(out[1],features[:,:,0].mean(1))}
        gradients={k:torch.autograd.grad(v.sum(),z,retain_graph=True)[0].detach() for k,v in objectives.items()}
    proof=dict(n=len(anchor),max_logit_delta=float(delta.max()),mean_logit_delta=float(delta.mean()),
               decision_agreement=int((exact0.argmax(1)==out[0].argmax(1)).sum()))
    with torch.no_grad():
        for k,g in gradients.items():
            size=power(g).mean(1,True).sqrt()
            unit=g/size.clamp_min(1.e-12)
            change=unit*power(anchor).mean(1,True).sqrt()*.0002
            plus,minus=reader(exact(torch.cat((anchor+change,anchor-change))))[0].chunk(2)
            improvement=divergence(plus,teacher)-divergence(minus,teacher)
            valid=(size.flatten()>1.e-9)&(improvement.abs()>1.e-6)
            if not (g.isfinite().all() and improvement.isfinite().all() and size.max()>0):
                raise FloatingPointError("Invalid feature gradients")
            proof[k]=dict(valid=int(valid.sum()),aligned=int(((improvement>0)&valid).sum()),
                          kl_difference_sum=float(improvement.sum()))
    return proof


@torch.no_grad()
def prepare(side,index,smoke=False):
    src=b.source_parent(side)
    bank=training_bank(side,src)
    extra=extra_bank(side,len(bank))
    mates=np.load(src/"mate.npy",allow_pickle=False)
    nl=b.ROLES[side][0]
    groups,levels=load_order(side,src,mates,nl)
    ids=fresh(groups,mates,nl)[index].flatten()
    trace=load_trace(side,len(bank))
    hard,htags=read_hard(side,src,len(bank))
    parent=native_model(side,"TC1",b.RUNS/TC).cuda()
    ref,exact,project=b.get_reader(side)
    guard=FrozenStudy("FG04")
    guard.begin_reader(ref)
    reader=FrozenReadout(side,ref)
    gen=torch.Generator(device="cuda").manual_seed(DRAW+index+1)
    chunk=10 if side=="lora" else 40
    total=0
    stored=None
    for start in range(0,len(ids),chunk):
        pos=ids[start:start+chunk]
        x=b.tensor(bank[pos,0])
        clean=reader(exact(x))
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
            if k<12:
                scene=torch.tensor(((levels[pos]+slot)%3+3*kind).tolist(),device=x.device)
            else:
                scene=torch.full_like(seq,-1 if k==18 else (2 if k<14 else 5))
            for code,current in obs:
                z0=parent(current)
                raw=reader(exact(current))
                base=reader(exact(z0))
                weights=intervention(reader,clean,base)
                target=alignment(side,s,x)
                info=torch.stack((seq,torch.full_like(seq,start//40),torch.full_like(seq,code),scene),1)
                values=(current,z0,target,clean[0],clean[2],clean[3],raw[0],base[0],weights,info)
                if not all(v.isfinite().all() for v in values):
                    raise FloatingPointError("Malformed fingerprint targets")
                if smoke or (start==0 and k==12):
                    torch.testing.assert_close(base[1],base[2][:,:,0].mean(1),rtol=3.e-5,atol=1.e-5)
                    torch.testing.assert_close(reader.r.classify_features(base[1]),base[0],rtol=3.e-5,atol=1.e-5)
                if smoke:
                    model=Recovery(b.N[side],parent).cuda().eval()
                    torch.testing.assert_close(model(current[:1]),z0[:1],rtol=2.e-4,atol=5.e-5)
                    torch.testing.assert_close(model(current),z0,rtol=0,atol=0)
                    with torch.enable_grad():
                        pred=model.editor(current,z0)
                        acts=reader(project(pred))
                        v=feature_loss(13,acts,clean[2],clean[3],clean[0],raw[0],base[0],weights)
                        v.backward()
                        g=torch.nn.utils.clip_grad_norm_(model.editor.parameters(),1.,error_if_nonfinite=True)
                        if not v.isfinite() or g<=0:
                            raise ValueError("Invalid identity gradient")
                    print("PROJECTION",check_projection(reader,project,exact,z0,clean[0],clean[2]),flush=True)
                    reader.close()
                    guard.end_reader(ref)
                    print("REAL_CHECKPOINT_NO_QUERY_PASS",side,float(g),flush=True)
                    return
                if start==0 and k==12:
                    proof=check_projection(reader,project,exact,z0,clean[0],clean[2])
                    b.save(b.RUNS/RUN/side/f"projection{index}.json",proof)
                if stored is None:
                    stored=[torch.empty((5000,*v.shape[1:]),dtype=v.dtype,device="cpu") for v in values]
                for dst,v in zip(stored,values,strict=True):
                    dst[total:total+chunk].copy_(v)
                total+=chunk
        print("LAYER_BANK",side,index,start+chunk,total,flush=True)
    reader.close()
    guard.end_reader(ref)
    if total!=5000:
        raise ValueError("Incomplete calibration records")
    with (b.RUNS/RUN/side/f"shard{index}.pt").open("xb") as f:
        torch.save(dict(header(side,index),data=stored),f)


def open_bank(side):
    data=[]
    for i in range(SHARDS):
        q=torch.load(str(b.RUNS/RUN/side/f"shard{i}.pt"),weights_only=True,map_location="cpu",mmap=True)
        if any(q.get(k)!=v for k,v in header(side,i).items()):
            raise ValueError("Wrong feature source or side")
        data.append(q["data"])
    return data,coverage(side,torch.cat([t[-1] for t in data]))


def batch(data,ids,idx):
    return [v.index_select(0,ids).cuda() for v in (data[:-1] if idx else data[:3])]


def auxiliary(idx,reader,project,z,targets):
    teacher,clean,relation_target,raw,anchor,weights=targets
    return feature_loss(idx,reader(project(z)),clean,relation_target,teacher,raw,anchor,weights)


def balance(idx,banks,reader,project):
    # The same 4 x 50 matched observations determine the initial gradient scale for every loss.
    gen=torch.Generator().manual_seed(SEED+81)
    norms=[]
    for data in banks:
        _,base,target,*extras=batch(data,batch_order(data[-1],gen)[0],idx)
        z=base.detach().requires_grad_(True)
        p=torch.autograd.grad(physical(z,base,target),z)[0]
        u=torch.autograd.grad(auxiliary(idx,reader,project,z,extras),z)[0]
        norms.append(torch.stack((power(p).sum(),power(u).sum())))
    p,u=torch.stack(norms).sum(0).sqrt()
    if not (p.isfinite() and u.isfinite() and u>0 and p>0):
        raise FloatingPointError("Invalid gradient scale")
    return float(.5*p/u)


def train(side,key,out):
    idx=design(key)
    banks,counts=open_bank(side)
    start=time.monotonic()
    ratio=0.
    if idx:
        ref,_,project=b.get_reader(side)
        guard=FrozenStudy("FG04")
        guard.begin_reader(ref)
        reader=FrozenReadout(side,ref)
        ratio=balance(idx,banks,reader,project)
    torch.manual_seed(SEED)
    net=Editor().cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.0006,weight_decay=.001,fused=True)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.000015)
    gen=torch.Generator().manual_seed(SEED)
    history=[]
    step=0
    print("GRADIENT_COEFFICIENT",side,key,ratio,flush=True)
    for epoch in range(EPOCHS):
        stats=torch.zeros(3,device="cuda")
        for i in torch.randperm(SHARDS,generator=gen).tolist():
            data=banks[i]
            for ids in batch_order(data[-1],gen):
                y,base,target,*extras=batch(data,ids,idx)
                opt.zero_grad(set_to_none=True)
                z=net(y,base)
                physics=physical(z,base,target)
                aid=auxiliary(idx,reader,project,z,extras) if idx else physics.new_zeros(())
                loss=physics+ratio*aid
                if not loss.isfinite():
                    raise FloatingPointError("Non-finite training objective")
                loss.backward()
                g=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                sched.step()
                step+=1
                stats+=torch.stack((physics.detach(),aid.detach(),g))
                if step in (1,10) or step%200==0:
                    print("FIT",side,key,step,STEPS,float(loss),round(time.monotonic()-start,2),flush=True)
        history.append((stats/(STEPS//EPOCHS)).tolist())
    if idx:
        reader.close()
        guard.end_reader(ref)
    if step!=STEPS:
        raise ValueError("Wrong step count")
    elapsed=time.monotonic()-start
    full=Recovery(b.N[side],native_model(side,"TC1",b.RUNS/TC))
    full.editor.load_state_dict(net.cpu().state_dict())
    b.save(out/"coverage.json",counts)
    export(out/"final.pt",full)
    b.save(out/"frozen.json",dict(metadata(side,key),weight=ratio,history=history,
           params=sum(p.numel() for p in full.parameters()),trainable=sum(p.numel() for p in net.parameters()),
           peak_MiB=torch.cuda.max_memory_allocated()//2**20,seconds=elapsed))
    print("FROZEN",side,key,step,elapsed,flush=True)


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
            raise ValueError("Wrong fingerprint model, side, loss or parent")
        net=load(out/"final.pt",Recovery(b.N[side])).eval().requires_grad_(False).cuda()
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
