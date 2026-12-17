"""Train conditional spectral directions and score frozen observations independently."""
import sys
import time
import numpy as np
import torch
from torch.nn import functional as F

import bindings as b
import efficient_run as clean
from band_space import ARMS, BandInverse, spectral, norm, tangent, RANK
from band_space_data import (BATCH,EPOCHS,PAIRS,RUN,SEED,SHARDS,entry,plan,build,
                             cache,exposure,alignment)
from export_unified_g import native_model
from fit import policy,export,load,guide
from frozen_guide_run import FrozenStudy
from iq_inverse import power
from measure_run import predict_native
from packet_metric_run import RUN as PARENT


def metadata(side,key):
    if side not in b.SIDES or key not in ARMS:
        raise ValueError("Unsupported band reconstruction")
    i=ARMS.index(key)
    return dict(side=side,stage=key,teacher=bool(i%2),uniform=i>=8,
                steps=EPOCHS*800*2*PAIRS//BATCH[side],base_steps=0,seed=SEED,
                source=(b.RUNS/b.RX_RUN/side if side=="wisig" else b.LEGACY_PARENT/side).as_posix(),
                parent=entry(side).as_posix(),reader_seed=clean.reader_seed(side),rank=RANK,
                U_label_reads=0,target_reads=0,labelled_identity_updates=False,
                g_updated=True,f_updated=False,student_to_g=False,
                feedback_steps=0,pseudo_accepted=0,pseudo_exposure=0)


def objective(side,solver,inputs,basis,guide_data=None,strength=0.):
    desc,c,x,physics,ids,twins=inputs
    z,direction,u,noise,spread,harm,_,_=solver(desc,c,basis,aux=True)
    goal=alignment(side,desc[:,0],x)
    f=spectral(goal)
    truth=f/norm(f)
    diff=power(direction-truth).sum(-1)
    prev=power(u-truth).sum(-1)
    ln_noise,transfer=physics.unbind(1)
    w=(power(f).mean(-1)+.001).sqrt()
    w=w/w.mean((1,2),keepdim=True)
    # Estimate the composed, identifiable tangent correction rather than an arbitrary inverse.
    residual=tangent(direction-truth,u)
    physical=(power(residual).sum(-1)*transfer).mean()
    loss=((.25+.75*w)*diff).mean()+.12*physical+.12*power(z-goal).mean()
    risk=(diff.detach()>prev+.0001).float()
    loss=loss+.008*F.binary_cross_entropy_with_logits(harm,risk)
    loss=loss+.012*F.smooth_l1_loss(noise,ln_noise,beta=.3)
    loss=loss+.012*F.smooth_l1_loss(spread,diff.detach().clamp_min(1.e-7).log()/6.,beta=.3)
    # Only a change of thermal noise is shared by these two aligned realizations.
    pair=power(residual[0::2]-residual[1::2]).sum(-1).mean((1,2))
    loss=loss+.08*(pair*twins).mean()
    if strength:
        ref,project,teacher,h0=guide_data
        pred,h=b.forward(ref,project(z),side)
        confidence=teacher[ids[::2]].softmax(1).amax(1)
        paired=((1.-F.cosine_similarity(h[::2],h[1::2]))*confidence).mean()
        loss=loss+strength*(.075*guide(pred,h,teacher[ids],h0[ids])+.03*paired)
    return loss,(prev.mean()-diff.mean()).detach()


def get_teacher(side):
    ref,exact,project=b.get_reader(side)
    check=FrozenStudy("FG04")
    check.begin_reader(ref)
    _,teacher,h0=clean.read_cache(side,b.RUNS/clean.RUN/side)
    return (ref,project,teacher,h0),check,exact


def model(side,key):
    return BandInverse(key,b.N[side],native_model(side,"PM0",b.RUNS/PARENT)).cuda()


def smoke(side):
    m=model(side,"BS5")
    pos,y,x,desc,c,physics=build(side,0,m.prior,True)
    m.basis.copy_(torch.eye(16,dtype=torch.complex64,device=y.device)[:,:RANK])
    guide_data,guard,exact=get_teacher(side)
    # Paired smoke uses two identical copies of the same real observation.
    def duplicate(t):
        return t[:4].repeat_interleave(2,0)
    ids=torch.tensor(pos[:4].tolist(),device=x.device)
    data=tuple(duplicate(v) for v in (desc,c,x,physics,ids))+(x.real.new_zeros(4),)
    loss,_=objective(side,m.solver,data,m.basis,guide_data,1.)
    loss.backward()
    if not torch.isfinite(loss) or any(p.grad is not None for p in m.prior.parameters()):
        raise ValueError("Invalid gradient or unfrozen parent")
    if torch.nn.utils.clip_grad_norm_(m.solver.parameters(),1.,error_if_nonfinite=True)<=0:
        raise ValueError("Missing spectral gradient")
    guard.end_reader(guide_data[0])
    with torch.no_grad():
        z=m(y)
        torch.testing.assert_close(z,m.solver(desc,c,m.basis),rtol=1.e-4,atol=2.e-5)
        torch.testing.assert_close(z[:1],m(y[:1]),rtol=2.e-4,atol=5.e-5)
        pred,_=b.forward(guide_data[0],exact(z),side)
        if pred.shape!=(len(y),b.CLASSES[side]) or not pred.isfinite().all():
            raise ValueError("Invalid readout")
    print("REAL_CHECKPOINT_NO_QUERY_PASS",side,flush=True)


def train(side,key,out):
    meta=metadata(side,key)
    torch.manual_seed(SEED)
    m=model(side,key)
    data,bases=cache(side,out.parent)
    m.basis.copy_(bases[5])
    teacher=None
    if meta["teacher"]:
        teacher,guard,_=get_teacher(side)
    opt=torch.optim.AdamW(m.solver.parameters(),lr=.0007,weight_decay=.0005,fused=True)
    total=meta["steps"]
    def rate(step):
        if step<80:
            return .05+.95*step/80
        return .02+.49*(1.+np.cos(np.pi*(step-80)/(total-80)))
    sched=torch.optim.lr_scheduler.LambdaLR(opt,rate)
    visits=torch.zeros(800,25,dtype=torch.long)
    codes=plan(meta["uniform"])
    gen=torch.Generator().manual_seed(SEED)
    start=time.monotonic()
    step=0
    for epoch in range(EPOCHS):
        for rows in torch.randperm(800*PAIRS,generator=gen).split(BATCH[side]//2):
            step+=1
            pack=rows.div(PAIRS,rounding_mode="floor").repeat_interleave(2)
            pair=rows%PAIRS
            draw=codes[pair].flatten()
            visits.index_put_((pack,draw),torch.ones_like(pack),accumulate=True)
            inputs=(data["fields"][pack,draw].cuda(),data["gates"][pack,draw].cuda(),
                    data["x"][pack].cuda(),data["stats"][pack,draw].cuda(),
                    data["ids"][pack].cuda(),(pair<6).float().cuda())
            # Different packet groups see a basis fitted without their receiver.
            crossfit=bases[data["rx"][pack].cuda()]
            opt.zero_grad(set_to_none=True)
            weight=min(1.,max(0.,(step/total-.2)/.2)) if teacher else 0.
            loss,delta=objective(side,m.solver,inputs,crossfit,teacher,weight)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite band loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.solver.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            sched.step()
            if step in (1,10,total) or step%200==0:
                print("FIT",side,key,step,total,float(loss.detach()),round(time.monotonic()-start,1),
                      "direction_gain",float(delta),flush=True)
    if step!=total:
        raise ValueError("Unexpected training budget")
    if teacher:
        guard.end_reader(teacher[0])
    b.save(out/"coverage.json",exposure(side,data,visits,meta["uniform"]))
    export(out/"final.pt",m)
    b.save(out/"frozen.json",dict(meta,params=sum(p.numel() for p in m.parameters()),
            trainable=sum(p.numel() for p in m.solver.parameters()),basis_elements=m.basis.numel(),
            peak_MiB=torch.cuda.max_memory_allocated()//2**20,seconds=time.monotonic()-start))
    print("FROZEN",side,key,flush=True)


def run(stage,side,key=None):
    if side not in b.SIDES:
        raise ValueError("Unknown side")
    if stage=="smoke":
        return smoke(side)
    if stage in [f"shard{i}" for i in range(SHARDS)]:
        return build(side,int(stage[-1]),native_model(side,"PM0",b.RUNS/PARENT).cuda())
    meta=metadata(side,key)
    out=b.RUNS/RUN/side/key
    if stage=="train":
        train(side,key,out)
    elif stage=="predict":
        actual=b.read(out/"frozen.json")
        if any(k not in actual or actual[k]!=v for k,v in meta.items()):
            raise ValueError("Wrong spectral checkpoint")
        net=load(out/"final.pt",BandInverse(key,b.N[side])).eval().requires_grad_(False).cuda()
        predict_native(side,key,out,net)
    elif stage=="score" and side=="wisig":
        from score import score
        score(out,side,key)
    else:
        raise ValueError("Unknown stage or unauthorized truth side")


if __name__=="__main__":
    policy()
    if sys.argv[2]=="wisig":
        import rx_run
        rx_run.bind()
    run(*sys.argv[1:])
