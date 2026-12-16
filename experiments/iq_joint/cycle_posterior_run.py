"""Train an independent source-only burst model and freeze the final assigned step."""
import sys
import time
import numpy as np
import torch
from torch.nn import functional as F

import bindings as b
import efficient_run as clean
from cycle_posterior import CyclePosterior, ARMS, targets, RANK
from fit import policy, export, load, guide
from frozen_guide_run import FrozenStudy
from hard_replay import Replay
from iq_inverse import power, gradient, delay
from measure_run import predict_native
from observable_run import directed
from refine_run import training_bank

RUN="20261217-phase1-iq-cycle-posterior-wisig-lora-m8-r60"
SEED=2026121781
STEPS={"wisig":6268,"lora":16600}
BATCH={"wisig":96,"lora":16}


def phase_match(x,z):
    # Phase is not observable separately from the common complex channel.
    a=(z.detach()*x.conj()).mean(1,True)
    return x*torch.where(a.abs()>.00001,a/a.abs().clamp_min(1.e-5),torch.ones_like(a))


def losses(net,ref,project,cache,side,batch,strength):
    ids,x,y,signal,offset,trace=batch
    z,rx,logits,state=net(y,aux=True)
    index=torch.tensor(ids.tolist(),device=y.device,dtype=torch.long)
    features0,teacher,h0=(t.index_select(0,index) for t in cache)
    same=trace[...,12].sum(1)==0
    timing=torch.where(same,0,1+offset)
    target=torch.where(offset[:,None].bool(),delay(signal,-24),signal)
    goal=phase_match(x,z)
    err=z-goal
    mse=power(err).mean()
    # Preserve differences within a source receiver under a common simulator draw.
    k=len(x)//2
    aligned=z*(x*goal.conj()).mean(1,True)
    pair=power((aligned[:k]-aligned[k:])-(x[:k]-x[k:])).mean(1)
    apart=power(x[:k]-x[k:]).mean(1).clamp_min(.05)
    wave=mse+.18*power(gradient(err)).mean()+.08*(pair/apart).clamp_max(4.).mean()
    wave=wave+.45*power(rx-target).mean()+2.*(same*power(z-x).mean(1)).mean()
    physical=F.smooth_l1_loss(state,targets(trace),beta=.15)
    loss=wave+.20*F.cross_entropy(logits,timing)+.18*physical
    confidence,label=teacher.softmax(1).max(1)
    accepted=confidence>=.95
    if strength:
        features=project(z)
        pred,h=b.forward(ref,features,side)
        identity=.23*guide(pred,h,teacher,h0)+.08*(F.cross_entropy(
            pred,label,reduction="none")*accepted).mean()
        identity=identity+.08*F.smooth_l1_loss(features,features0)+.12*directed(h,h0,confidence,trace)
        loss=loss+strength*identity
    return loss,accepted,torch.stack((mse.detach(),physical.detach(),(logits.argmax(1)==timing).float().mean()))


def contract(side,key,src):
    return dict(side=side,stage=key,steps=STEPS[side],seed=SEED,base_steps=0,
                source=src.as_posix(),parent=None,teacher=True,reader_seed=clean.reader_seed(side),
                U_label_reads=0,target_reads=0,labelled_identity_updates=False,
                g_updated=True,f_updated=False,student_to_g=False,feedback_steps=0,
                clean_basis_rows=1024,rank=RANK,n=b.N[side])


def train(side,key,folder,smoke=False):
    src=b.source_parent(side)
    bank=training_bank(side,src)
    mates=np.load(src/"mate.npy",allow_pickle=False)
    seed=SEED
    torch.manual_seed(seed)
    net=CyclePosterior(key,b.N[side])
    net.prepare(bank,seed)
    net=net.cuda()
    sampler=Replay(mates,b.ROLES[side][0],side,seed,src,"uniform")
    ref,exact,project=b.get_reader(side)
    check=FrozenStudy("FG04")
    check.begin_reader(ref)
    cache=clean.read_cache(side,b.RUNS/clean.RUN/side)
    opt=torch.optim.AdamW(net.parameters(),lr=.00032,weight_decay=.0005,fused=True)
    total=STEPS[side]
    def schedule(step):
        if step<300:
            return .05+.95*step/300
        return .02+.49*(1.+np.cos(np.pi*(step-300)/(total-300)))
    sched=torch.optim.lr_scheduler.LambdaLR(opt,schedule)
    half=BATCH[side]//2
    accepted=torch.zeros((),dtype=torch.long,device="cuda")
    exposure=0
    tic=time.monotonic()
    for step in range(1,(1 if smoke else total)+1):
        batch=sampler(bank,mates,b.ROLES[side][0],None,half,side)
        if smoke:
            for j,w in ((11,batch[3]),(12,batch[2]-batch[3])):
                torch.testing.assert_close(batch[5][...,j],power(w).reshape(len(w),-1,64).mean(-1),
                                           rtol=2e-5,atol=2e-6)
        opt.zero_grad(set_to_none=True)
        # Let the timing and inverse begin converging before the frozen reader guides IQ.
        strength=1. if smoke else min(1.,max(0.,(step/total-.05)/.15))
        value,keep,stats=losses(net,ref,project,cache,side,batch,strength)
        if not value.isfinite():
            raise FloatingPointError("Non-finite loss")
        value.backward()
        norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        if smoke and (norm<=0 or net.channel[-1].weight.grad.norm()<=0 or net.decode[-1].weight.grad.norm()<=0):
            raise ValueError("Incomplete restoration gradient")
        opt.step()
        sched.step()
        accepted+=keep.view(2,half)[:,half//4:].sum()
        exposure+=2*(half-half//4)
        if step in (1,10) or step%400==0 or step==total:
            print("FIT",side,key,step,total,float(value.detach()),round(time.monotonic()-tic,1),
                  int(accepted),exposure,flush=True)
            print("SOURCE_MSE_STATE_TIMING",*stats.tolist(),flush=True)
    check.end_reader(ref)
    if smoke:
        with torch.no_grad():
            y=batch[2]
            z=net.eval()(y)
            score,_=b.forward(ref,exact(z),side)
            if score.shape!=(len(y),b.CLASSES[side]) or not score.isfinite().all():
                raise ValueError("Invalid frozen readout")
            torch.testing.assert_close(z[:1],net(y[:1]),rtol=2.e-4,atol=5.e-5)
        print("REAL_CHECKPOINT_NO_QUERY_PASS",side,flush=True)
        return
    coverage=sampler.coverage()
    sampler.validate_coverage(coverage)
    b.save(folder/"coverage.json",coverage)
    export(folder/"final.pt",net)
    params=sum(p.numel() for p in net.parameters())
    b.save(folder/"frozen.json",dict(contract(side,key,src),params=params,trainable=params,
           pseudo_accepted=int(accepted),pseudo_exposure=exposure,peak_MiB=torch.cuda.max_memory_allocated()//2**20,
           seconds=time.monotonic()-tic))
    print("FROZEN",side,key,flush=True)


def run(stage,side,key=None):
    if stage=="smoke":
        key="CP3"
    if side not in b.SIDES or key not in ARMS:
        raise ValueError("Not a cycle-posterior row")
    out=b.RUNS/RUN/side/key
    if stage in ("smoke","train"):
        train(side,key,out,stage=="smoke")
    elif stage=="predict":
        meta=b.read(out/"frozen.json")
        if any(k not in meta or meta[k]!=v for k,v in contract(side,key,b.source_parent(side)).items()):
            raise ValueError("Wrong frozen source")
        net=load(out/"final.pt",CyclePosterior(key,b.N[side])).eval().requires_grad_(False).cuda()
        predict_native(side,key,out,net)
    elif stage=="score" and side=="wisig":
        from score import score
        score(out,side,key)
    else:
        raise ValueError("Unsupported phase or truth side")


if __name__=="__main__":
    policy()
    if sys.argv[2]=="wisig":
        import rx_run
        rx_run.bind()
    run(*sys.argv[1:])
