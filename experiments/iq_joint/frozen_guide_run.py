"""Use only frozen original PAMF for differentiable identity guidance; optimize G alone."""
import sys

import torch
from torch.nn import functional as F
import action_run as first
import bindings as b
from iq_inverse import power
from many import Many
from noise_action_run import frame_energy
from panel import FROZEN_GUIDE_ARMS as ARMS
from unified_g_run import UnifiedStudy

RUN="20261216-phase1-iq-frozen-guidance-wisig-lora-m24-r57"


def margin(scores,label):
    chosen=scores.gather(1,label[:,None]).squeeze(1)
    others=scores.masked_fill(F.one_hot(label,scores.shape[1]).bool(),-torch.inf)
    return chosen-others.amax(1)


def selective(pred,prior,teacher,group):
    with torch.no_grad():
        confidence,label=teacher.softmax(1).max(1)
        start=margin(prior,label)
        accept=confidence>=.95
        protect=accept & (start>0)
        repair=accept & (start<=0)
        # Avoid matching an unbounded margin on the easiest source examples.
        reference=start.clamp(0,1.5)
    now=margin(pred,label)
    loss=0.
    if group!=1:
        loss=.04*(protect*F.relu(reference-now)).mean()
    if group!=0:
        loss=loss+.04*(repair*F.relu(1.-now)).mean()
    return loss


def limit_conflict(loss,z,truth):
    # In each complex 64-point block, remove only the component for which a
    # descent step on identity would increase squared distance to the waveform target.
    grad=torch.autograd.grad(loss,z,retain_graph=True)[0].detach()
    with torch.no_grad():
        error=(z-truth).reshape(len(z),-1,64)
        dot=(grad.reshape_as(error)*error.conj()).real.sum(2,keepdim=True)
        denom=power(error).sum(2,keepdim=True).clamp_min(1.e-10)
        correction=(-dot/denom).clamp_min(0)*error
    return loss+((z-z.detach())*correction.reshape_as(z).conj()).real.sum()


class FrozenStudy(UnifiedStudy):
    def __init__(self,row):
        if row not in ARMS:
            raise ValueError("Not a frozen-guidance arm")
        i=ARMS.index(row)
        super().__init__("UG13" if i%2 else "UG12")
        self.group=i//2
        self.anchor=self.group==5

    def model(self,arm,checkpoint=None):
        net=super().model(arm,checkpoint)
        if checkpoint is not None:
            # Separate non-trainable baseline, never a child of G or exported with it.
            self.prior=first.load(checkpoint,Many("N5")).eval().requires_grad_(False).cuda()
        return net

    def begin_reader(self,ref):
        if any(m.training for m in ref.modules()) or any(p.requires_grad for p in ref.parameters()):
            raise ValueError("Original PAMF must be in frozen evaluation mode")
        self.before={k:v.detach().clone() for k,v in ref.state_dict().items()}

    def end_reader(self,ref):
        for key,t in ref.state_dict().items():
            if not torch.equal(self.before[key],t):
                raise ValueError("PAMF state changed: "+key)
        if any(p.grad is not None for p in ref.parameters()):
            raise ValueError("PAMF accumulated gradients")
        print("FROZEN_READER_UNCHANGED",len(self.before),flush=True)

    def objectives(self,ref,project,side,batch,teacher,pred,z,identity):
        _,x,y,signal,offset,_=batch
        with torch.no_grad():
            baseline=self.prior(y)
            previous,_=b.forward(ref,project(baseline),side)
            truth=torch.where(offset[:,None].bool(),x,signal)
        identity=identity+selective(pred,previous,teacher,self.group)
        if self.group>=4:
            identity=limit_conflict(identity,z,truth)
        if self.group>=3:
            init=frame_energy(baseline-truth,64)
            error=frame_energy(z-truth,64)
            identity=identity+.04*(F.relu(error-init)/(init+.002)).mean()
        return identity


def run(stage,side,row=None):
    if stage=="smoke":
        row="FG11"
    study=FrozenStudy(row)
    first.run(stage,side,study.arm,row=row,run_id=RUN,study=study)


if __name__=="__main__":
    first.policy()
    if sys.argv[2]=="wisig":
        import rx_run
        rx_run.bind()
        first.joint.N5_RUN=first.WISIG_PARENT
    run(*sys.argv[1:])
