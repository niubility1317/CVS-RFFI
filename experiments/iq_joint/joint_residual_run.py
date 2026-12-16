"""Train a shared IQ recovery design independently on each side. No PAMF updates."""
import sys
import torch
import action_run as first
from fit import policy
from frozen_guide_run import FrozenStudy
from iq_inverse import power
from many import Many
from panel import JOINT_RESIDUAL_ARMS as ARMS
from residual_fit import JointResidual
from twin_replay import TwinReplay
from unified_g_run import UnifiedG

RUN="20261217-phase1-iq-joint-residual-wisig-lora-m16-r59"


class CoupledG(UnifiedG):
    def __init__(self,row,checkpoint=None):
        if row not in ARMS:
            raise ValueError("Unknown residual design")
        super().__init__("UG16",checkpoint)
        self.fit_inner=row not in ("JFJ","JFK")
        if row!="JFD":
            kind={"JFE":"diagonal","JFK":"direct"}.get(row,"joint")
            self.path.joint=JointResidual(kind,row in ("JFG","JFH","JFI"))

    def compute(self,y,omit,training,intervene=None):
        z,s,timing,local=super().compute(y,omit,True,intervene)
        info=None
        if hasattr(self.path,"joint") and omit not in ("joint","context","path","actions"):
            z,info=self.path.joint(z,s,timing,local)
        return z,s,timing,(local,info) if training else None

    def simulation_loss(self,state,z,x,signal,offset,trace,*,received):
        local,info=state
        loss=super().simulation_loss(local,z,x,signal,offset,trace,received=received)
        if info is not None:
            truth=torch.where(offset[:,None].bool(),x,signal)
            loss=loss+self.path.joint.supervise(info,truth,fit=self.fit_inner)
        return loss


class ResidualStudy(FrozenStudy):
    def __init__(self,key):
        if key not in ARMS:
            raise ValueError(key)
        super().__init__("FG04")
        self.key=key
        self.extra=True

    def model(self,arm,checkpoint=None):
        if arm!="AF0":
            raise ValueError("Original frozen reader required")
        self.net=CoupledG(self.key,checkpoint)
        if checkpoint is not None:
            self.prior=first.load(checkpoint,Many("N5")).eval().requires_grad_(False).cuda()
        return self.net

    def sample(self,mates,nL,side,seed,src):
        if self.key not in ("JFH","JFI"):
            return super().sample(mates,nL,side,seed,src)
        self.sampler=TwinReplay(mates,nL,side,seed,src,first.STEPS[side],8 if side=="lora" else 48)
        return self.sampler

    def objectives(self,ref,project,side,batch,teacher,pred,z,identity):
        value=super().objectives(ref,project,side,batch,teacher,pred,z,identity)
        if self.key=="JFH":
            # Only fixed-channel, independently redrawn twins have the same IQ target.
            selected=self.sampler.twins
            scale=batch[5][::2,:,12].mean(1)+.002
            discrepancy=power(z[::2]-z[1::2]).mean(1)/scale
            value=value+.015*(selected*discrepancy).mean()
        return value

    def check_gradient(self,g):
        super().check_gradient(g)
        if self.key!="JFD" and g.path.joint.out.weight.grad.norm()<=0:
            raise ValueError("No fusion gradient")


def run(stage,side,row=None):
    if stage=="smoke":
        row="JFH"
    study=ResidualStudy(row)
    first.run(stage,side,study.arm,row=row,run_id=RUN,study=study)


if __name__=="__main__":
    policy()
    if sys.argv[2]=="wisig":
        import rx_run
        rx_run.bind()
        first.joint.N5_RUN=first.WISIG_PARENT
    run(*sys.argv[1:])
