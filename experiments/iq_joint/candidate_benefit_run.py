"""Fit in a separate source partition, preserving all generated waveforms and TC1."""
import sys
import time
import numpy as np
import torch

import bindings as b
from action_surface_run import coverage,energy,load_order,load_trace,read_hard,training_bank,extra_bank,SHARDS
from candidate_benefit import ARMS,EDITORS,Benefits,Recovery,Proposals,design,origin,loss,utility,choose
from export_unified_g import native_model
from fit import policy,load,export
from frozen_guide_run import FrozenStudy
from iq_inverse import power
from measure_run import predict_native
from repeated_benefit_run import extra_ids,EXTRA
from risk_field_run import clip_folds
from twin_residual_run import RUN as TWIN,TC,metadata as twin_meta

RUN="20261217-phase1-iq-candidate-benefit-wisig-lora-m16-r75"
SEED=2026122102
STEPS=1200


def metadata(side,key):
    joint,guard,hold=design(key)
    first=origin(key)
    anchor=twin_meta(side,EDITORS[0])
    return dict(side=side,stage=key,teacher=True,joint=joint,guard=guard,hold=hold,
                steps=STEPS,base_steps=0,seed=SEED,draw_seed=EXTRA,offset=SHARDS,batch=100,epochs=6,
                source=anchor["source"],bank=(b.RUNS/RUN/side).as_posix(),origin=first,
                reused=hold,updates=0 if hold else STEPS,parent=anchor["parent"],
                editors=(b.RUNS/TWIN/side).as_posix(),reader_seed=anchor["reader_seed"],
                U_label_reads=0,target_reads=0,labelled_identity_updates=False,
                g_updated=True,f_updated=False,student_to_g=False,
                feedback_steps=0,pseudo_accepted=0,pseudo_exposure=0)


def load_pool(side):
    model=Proposals(b.N[side])
    model.base=native_model(side,"TC1",b.RUNS/TC)
    for i,k in enumerate(EDITORS):
        full=native_model(side,k,b.RUNS/TWIN)
        model.edits[i]=full.editor
    return model.eval().requires_grad_(False)


@torch.no_grad()
def prepare(side,index,smoke=False):
    src=b.source_parent(side)
    bank=training_bank(side,src)
    extra=extra_bank(side,len(bank))
    mates=np.load(src/"mate.npy",allow_pickle=False)
    nl=b.ROLES[side][0]
    groups,levels=load_order(side,src,mates,nl)
    ids=extra_ids(groups,mates,nl,EXTRA)[index+SHARDS].flatten()
    trace=load_trace(side,len(bank))
    hard,htags=read_hard(side,src,len(bank))
    pool=load_pool(side).cuda()
    ref,exact,_=b.get_reader(side)
    guard=FrozenStudy("FG04")
    guard.begin_reader(ref)
    def read(z):
        return b.forward(ref,exact(z),side)[0]
    gen=torch.Generator(device="cuda").manual_seed(EXTRA+index+SHARDS+1)
    chunk=10 if side=="lora" else 40
    out=[]
    for start in range(0,len(ids),chunk):
        pos=ids[start:start+chunk]
        x=b.tensor(bank[pos,0])
        teacher=read(x)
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
                candidates,ctx,local=pool(current)
                pred=torch.cat([read(v) for v in candidates.flatten(0,1).split(48)]).view(chunk,9,-1)
                labels=utility(pred,teacher)
                info=torch.stack((seq,torch.full_like(seq,start//40),torch.full_like(seq,code),scene),1)
                if not all(t.isfinite().all() for t in (candidates,ctx,local,labels)):
                    raise FloatingPointError("Invalid intervention batch")
                if smoke:
                    torch.testing.assert_close(candidates[:,0],pool.base(current),rtol=2.e-4,atol=5.e-5)
                    for j in (0,7):
                        control=native_model(side,EDITORS[j],b.RUNS/TWIN).cuda()
                        torch.testing.assert_close(candidates[:1,j+1],control(current[:1]),rtol=2.e-4,atol=5.e-5)
                    head=Benefits("BQ7").cuda()
                    with torch.enable_grad():
                        rx=torch.arange(chunk,device="cuda")%5
                        val=loss(head(ctx,local),labels,rx)
                        val.backward()
                        if not val.isfinite() or clip_folds(head).min()<=0:
                            raise ValueError("Invalid benefit gradient")
                    pick=head.choice(ctx,local)
                    out0=choose(candidates,pick)
                    candidates1,x1,f1=pool(current[:1])
                    torch.testing.assert_close(out0[:1],choose(candidates1,head.choice(x1,f1)),rtol=2.e-4,atol=5.e-5)
                    guard.end_reader(ref)
                    print("REAL_CHECKPOINT_NO_QUERY_PASS",side,flush=True)
                    return
                out.append([v.cpu() for v in (ctx,local,labels,info)])
        print("BENEFIT_BANK",side,index,start+chunk,len(out)*chunk,flush=True)
    guard.end_reader(ref)
    data=[torch.cat(v) for v in zip(*out,strict=True)]
    if len(data[-1])!=5000:
        raise ValueError("Partial source shard")
    with (b.RUNS/RUN/side/f"shard{index}.pt").open("xb") as f:
        torch.save(dict(index=index,meta=metadata(side,ARMS[0]),data=data),f)


def bank(side,*,with_ids=False):
    data=[]
    for i in range(SHARDS):
        q=torch.load(b.RUNS/RUN/side/f"shard{i}.pt",map_location="cpu",weights_only=True)
        if q["meta"]!=metadata(side,ARMS[0]) or q["index"]!=i:
            raise ValueError("Wrong side or source bank")
        data.append(q["data"])
    ctx,local,labels,info=[torch.cat(v) for v in zip(*data,strict=True)]
    counts=coverage(side,info)
    data=ctx.cuda(),local.cuda(),labels.cuda(),info[:,1].cuda(),counts
    return (*data,info) if with_ids else data


def fit_or_bind(side,key,out):
    meta=metadata(side,key)
    model=Recovery(key,b.N[side])
    if meta["reused"]:
        root=out.parent/meta["origin"]
        expected=metadata(side,meta["origin"])
        previous=b.read(root/"frozen.json")
        if any(previous.get(k)!=v for k,v in expected.items()):
            raise ValueError("Wrong benefit model or receiver")
        load(root/"final.pt",model)
        counts=b.read(root/"coverage.json")
        history=previous["history"]
        peak=0
        elapsed=0.
    else:
        x,local,target,rx,counts=bank(side)
        torch.manual_seed(SEED)
        net=Benefits(key).cuda()
        opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.001,fused=True)
        sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.00005)
        groups=[(rx==i).nonzero().flatten() for i in range(5)]
        history=[]
        start=time.monotonic()
        step=0
        for epoch in range(6):
            order=torch.stack([q[torch.randperm(len(q),device="cuda")] for q in groups],1)
            total=0.
            for part in order.split(20):
                ix=part.flatten()
                opt.zero_grad(set_to_none=True)
                out_value=net(x[ix],local[ix])
                val=loss(out_value,target[ix],rx[ix])
                if not val.isfinite():
                    raise FloatingPointError("Invalid loss")
                val.backward()
                clip_folds(net)
                opt.step()
                sched.step()
                step+=1
                total+=val.detach()
                if step in (1,10) or step%200==0:
                    print("FIT",side,key,step,STEPS,float(val),round(time.monotonic()-start,2),flush=True)
            history.append(float(total/len(order.split(20))))
        if step!=STEPS:
            raise ValueError("Incomplete training")
        elapsed=time.monotonic()-start
        peak=torch.cuda.max_memory_allocated()//2**20
        model.pool=load_pool(side)
        model.head.load_state_dict(net.cpu().state_dict())
    b.save(out/"coverage.json",counts)
    export(out/"final.pt",model)
    b.save(out/"frozen.json",dict(meta,history=history,
           params=sum(p.numel() for p in model.parameters()),trainable=sum(p.numel() for p in model.head.parameters()),
           peak_MiB=peak,seconds=elapsed))
    print("FROZEN",side,key,meta["origin"],flush=True)


def run(stage,side,key=None):
    if side not in b.SIDES:
        raise ValueError("Unknown side")
    if stage=="smoke":
        return prepare(side,0,True)
    if stage in [f"shard{j}" for j in range(SHARDS)]:
        return prepare(side,int(stage[-1]))
    meta=metadata(side,key)
    out=b.RUNS/RUN/side/key
    if stage=="train":
        fit_or_bind(side,key,out)
    elif stage=="predict":
        actual=b.read(out/"frozen.json")
        if any(k not in actual or actual[k]!=v for k,v in meta.items()):
            raise ValueError("Mismatched model or side")
        net=load(out/"final.pt",Recovery(key,b.N[side])).eval().requires_grad_(False).cuda()
        predict_native(side,key,out,net)
    elif stage=="score" and side=="wisig":
        from score import score
        score(out,side,key)
    else:
        raise ValueError("Invalid stage or scoring location")


if __name__=="__main__":
    policy()
    if sys.argv[2]=="wisig":
        import rx_run
        rx_run.bind()
    run(*sys.argv[1:])
