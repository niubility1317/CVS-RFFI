"""Train a conditional inverse in the nonrepeating subspace on separate source banks."""
import sys
import time
import numpy as np
import torch
from torch.nn import functional as F

import bindings as b
import efficient_run as clean
from coherent_consensus import phase_tie
from export_unified_g import native_model
from fit import policy,export,load,guide
from frozen_guide_run import FrozenStudy
from hard_replay import Replay
from iq_inverse import delay,power
from measure_run import predict_native
from packet_metric_run import RUN as PARENT
from period_detail import DetailInverse,ARMS
from refine_run import training_bank


RUN="20261217-phase1-iq-period-detail-wisig-lora-m8-r66"
SEED=2026121805
STEPS={"wisig":3134,"lora":8300}
BATCH={"wisig":96,"lora":16}


def metadata(side,key):
    if side not in b.SIDES or key not in ARMS:
        raise ValueError("Unknown detail row")
    return dict(side=side,stage=key,steps=STEPS[side],seed=SEED,base_steps=0,
                source=(b.RUNS/b.RX_RUN/side if side=="wisig" else b.LEGACY_PARENT/side).as_posix(),
                parent=(b.RUNS/PARENT/side/"PM0"/"final.pt").as_posix(),
                teacher=key=="PD3",reader_seed=clean.reader_seed(side),orthogonal=key!="PD0",
                factorized=key in ARMS[2:],U_label_reads=0,target_reads=0,
                labelled_identity_updates=False,g_updated=True,f_updated=False,student_to_g=False,
                feedback_steps=0,pseudo_accepted=0,pseudo_exposure=0)


def losses(net,side,batch,reader,weight):
    ids,x,y,signal,offset,trace=batch
    z,prior,rot,gain,shift,scale,ds,dh=net(y,aux=True)
    f=net.frame
    goal=x if side=="wisig" else phase_tie(prior,x,torch.zeros_like(shift))[0]
    def projected(diff):
        v=f.grid(diff,rot)
        return v if net.key=="PD0" else f.detail(v)
    residual=projected(z-goal)/scale
    # Normalize each realization before focusing on hard draws.
    per=power(residual).mean((1,2))
    clean_mask=trace[...,12].sum(1)==0
    loss=(per*(1.+2.*clean_mask)).mean()
    if net.key in ARMS[2:]:
        # Use precisely the same shift, phase and gain as the observation branch.
        true_signal=gain*((1.-shift)*signal+shift*delay(signal,-24))
        # ds is the aligned signal minus prior. It is also the observed
        # difference minus the added noise. dh isolates the signal-to-ground gap.
        loss=loss+.3*power((ds-projected(true_signal-prior))/scale).mean()
        loss=loss+.3*power((dh-projected(true_signal-goal))/scale).mean()
    if weight:
        ref,project,cache=reader
        idx=torch.tensor(ids.tolist(),device=y.device,dtype=torch.long)
        teacher,h0=(m.index_select(0,idx) for m in cache)
        pred,h=b.forward(ref,project(z),side)
        consistency=1.-F.cosine_similarity(h[0::2],h[1::2])
        confidence=teacher.softmax(1).amax(1)[0::2]
        loss=loss+weight*(.09*guide(pred,h,teacher,h0)+.035*(consistency*confidence).mean())
    return loss,power(z-goal).mean().detach()


def train(side,key,out,smoke=False):
    src=b.source_parent(side)
    meta=metadata(side,key)
    if src.as_posix()!=meta["source"]:
        raise ValueError("Mismatch in source packet order")
    bank=training_bank(side,src)
    mates=np.load(src/"mate.npy",allow_pickle=False)
    torch.manual_seed(SEED)
    net=DetailInverse(key,b.N[side],native_model(side,"PM0",b.RUNS/PARENT)).cuda()
    sampler=Replay(mates,b.ROLES[side][0],side,SEED,src,"uniform")
    reader=None
    if meta["teacher"]:
        ref,exact,project=b.get_reader(side)
        check=FrozenStudy("FG04")
        check.begin_reader(ref)
        _,teacher,h0=clean.read_cache(side,b.RUNS/clean.RUN/side)
        reader=ref,project,(teacher,h0)
    params=[p for p in net.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(params,lr=.0006,weight_decay=.0005,fused=True)
    total=STEPS[side]
    def rate(step):
        if step<150:
            return .05+.95*step/150
        return .02+.49*(1.+np.cos(np.pi*(step-150)/(total-150)))
    sched=torch.optim.lr_scheduler.LambdaLR(opt,rate)
    tic=time.monotonic()
    for step in range(1,(1 if smoke else total)+1):
        batch=sampler(bank,mates,b.ROLES[side][0],None,BATCH[side]//2,side)
        if not np.array_equal(batch[0][::2],batch[0][1::2]):
            raise ValueError("Unmatched source views")
        if smoke:
            for j,v in ((11,batch[3]),(12,batch[2]-batch[3])):
                torch.testing.assert_close(batch[5][...,j],power(v).reshape(len(v),-1,64).mean(-1),
                                           rtol=2.e-5,atol=2.e-6)
        opt.zero_grad(set_to_none=True)
        weight=min(1.,max(0.,(step/total-.10)/.15)) if reader is not None else 0.
        loss,mse=losses(net,side,batch,reader,1. if smoke else weight)
        if not torch.isfinite(loss):
            raise FloatingPointError("Invalid training loss")
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        if smoke and (norm<=0 or any(p.grad is not None for p in net.prior.parameters())):
            raise ValueError("Missing gradient or unfrozen estimator")
        opt.step()
        sched.step()
        if step in (1,10,total) or step%400==0:
            print("FIT",side,key,step,total,float(loss.detach()),round(time.monotonic()-tic,1),
                  "mse",float(mse),flush=True)
    if reader is not None:
        check.end_reader(ref)
    if smoke:
        with torch.no_grad():
            y=batch[2]
            z=net.eval()(y)
            pred,_=b.forward(ref,exact(z),side)
            if pred.shape!=(len(y),b.CLASSES[side]) or not pred.isfinite().all():
                raise ValueError("Invalid frozen readout")
            torch.testing.assert_close(z[:1],net(y[:1]),rtol=2.e-4,atol=5.e-5)
        print("REAL_CHECKPOINT_NO_QUERY_PASS",side,flush=True)
        return
    coverage=sampler.coverage()
    sampler.validate_coverage(coverage)
    b.save(out/"coverage.json",coverage)
    export(out/"final.pt",net)
    b.save(out/"frozen.json",dict(meta,params=sum(p.numel() for p in net.parameters()),
           trainable=sum(p.numel() for p in params),peak_MiB=torch.cuda.max_memory_allocated()//2**20,
           seconds=time.monotonic()-tic))
    print("FROZEN",side,key,flush=True)


def run(stage,side,key=None):
    if stage=="smoke":
        key="PD3"
    meta=metadata(side,key)
    out=b.RUNS/RUN/side/key
    if stage in ("smoke","train"):
        train(side,key,out,stage=="smoke")
    elif stage=="predict":
        actual=b.read(out/"frozen.json")
        if any(k not in actual or actual[k]!=v for k,v in meta.items()):
            raise ValueError("Mismatched detail estimator")
        model=load(out/"final.pt",DetailInverse(key,b.N[side])).eval().requires_grad_(False).cuda()
        predict_native(side,key,out,model)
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
