"""Normalize one observation and add a distinct clean counterpart to the desired losses."""
import sys
import torch
import bindings as b
import action_run as first
from action_n5 import ActionN5
from fit import guide
from iq_inverse import power
from panel import ANCHOR_ARMS as ARMS

RUN="20261216-phase1-iq-gain-anchor-wisig-lora-m16-r41"
CLEAN_G=("AX2","AX4","AX5","AX6","AX7")
CLEAN_F=("AX3","AX4","AX5","AX6","AX7")


class UnitN5(ActionN5):
    def parts(self,y,omit):
        scale=power(y).mean(1,True).clamp_min(1e-12).sqrt()
        z,s,timing,state=super().parts(y/scale,omit)
        if state is not None:
            gains,base,basis=state
            state=gains,base*scale,basis*scale[:,None]
        return z*scale,s*scale,timing,state


class AnchorStudy:
    model=UnitN5

    def __init__(self,row):
        if row not in ARMS:
            raise ValueError("Invalid clean study row")
        self.row=row
        self.arm="AF8" if row=="AX7" else "AF7" if row in ("AX5","AX6","AX8") else "AF6"

    def at_step(self,step,total):
        if self.row=="AX6" and step<=total//2:
            return "AF6"
        return self.arm

    def feedback_steps(self,total):
        if self.row=="AX6":
            return total-total//2
        return total if self.arm=="AF7" else 0

    def clean_backward(self,g,ref,student,project,side,batch,cache):
        # The sampler presents two adjacent observations of each packet.
        # One extra restored clean per physical packet. No additional labels.
        use_g=self.row in CLEAN_G
        use_f=self.row in CLEAN_F
        if not (use_g or use_f):
            return
        ids=batch[0][::2]
        x=batch[1][::2]
        index=torch.tensor(ids.tolist(),device=x.device,dtype=torch.long)
        teacher,h0=(v.index_select(0,index) for v in cache[1:])
        with torch.set_grad_enabled(use_g):
            clean=g(x)
            features=project(clean)
        loss=0.
        if use_g:
            pred,h=b.forward(ref,features,side)
            loss=6.*power(clean-x).mean()+.16*guide(pred,h,teacher,h0)
        if use_f:
            # Isolate F anchoring: this new term never updates G.
            pred,h=b.forward(student,features.detach(),side)
            loss=loss+.15*guide(pred,h,teacher,h0)
        if not loss.isfinite():
            raise FloatingPointError("Nonfinite clean anchor")
        # Accumulate before the main forward to bound memory. Single step and
        # gradient clip for the sum of both passes, unchanged packet order.
        loss.backward()


def run(stage,side,row=None):
    if stage=="smoke":
        row="AX5"
    study=AnchorStudy(row)
    first.run(stage,side,study.arm,row=row,run_id=RUN,study=study)


if __name__=="__main__":
    first.policy()
    if sys.argv[2]=="wisig":
        import rx_run
        rx_run.bind()
        first.joint.N5_RUN=first.WISIG_PARENT
    run(*sys.argv[1:])
