"""Train a single IQ-to-IQ restorer. Keep the original same-side PAMF fixed."""
import sys
import torch
from torch import nn
from torch.nn import functional as F
import action_run as first
import gain_anchor_run as anchors
import noise_action_run as na
from iq_inverse import Residual, delay, gradient
from local_anchor_run import AnchoredN5
from observable_run import QualityFilter, directed, stage as set_stage
from panel import UNIFIED_G_ARMS as ARMS


def config(row):
    if row not in ARMS:
        raise ValueError("Unknown unified restorer")
    i=ARMS.index(row)
    group=i//2
    return ("AC%02d"%(i if i<10 else 6+i%2),group in (0,2,4,7,9),
            group>=5,group>=6,group>=8)


class ResidualTransfer(nn.Module):
    """Three complex taps each for what is left after local correction and its derivative."""
    def __init__(self):
        super().__init__()
        self.body=nn.Sequential(nn.Conv1d(12,96,1),*[Residual(96,d) for d in (1,2,4,8)])
        self.pool=nn.Sequential(nn.AdaptiveAvgPool1d(1),nn.Conv1d(96,96,1),nn.SiLU())
        self.emit=nn.Sequential(nn.Conv1d(100,96,1),nn.SiLU(),nn.Conv1d(96,12,1))
        nn.init.zeros_(self.emit[-1].weight)
        nn.init.zeros_(self.emit[-1].bias)

    def forward(self,y,s,q):
        h=self.body(QualityFilter.summaries(y,s))
        taps=self.emit(torch.cat((h+self.pool(h),q.transpose(1,2)),1)).tanh()
        taps=F.interpolate(taps,size=y.size(1),mode="linear",align_corners=False)
        a,b=torch.complex(taps[:,::2],taps[:,1::2]).chunk(2,1)
        def apply(k,v):
            return k[:,0]*v+.25*(k[:,1]*delay(v,1)+k[:,2]*delay(v,-1))
        return .08*apply(a,y-s)+.025*apply(b,gradient(s))


class UnifiedG(AnchoredN5):
    def __init__(self,row,checkpoint=None):
        base,_,_,_,extra=config(row)
        super().__init__(base,checkpoint)
        if extra:
            self.path.transfer=ResidualTransfer()


def paired_identity(h,clean,confidence,trace):
    return .16*directed(h,clean,confidence,trace)


class UnifiedStudy(na.LocalStudy):
    def __init__(self,row):
        _,self.anchor,self.staged,use_pairs,self.extra=config(row)
        super().__init__("NA13" if ARMS.index(row)%2 else "NA12")
        self.row=row
        self.arm="AF0"
        self.alignment=paired_identity if use_pairs else None

    def model(self,arm,checkpoint=None):
        if arm!="AF0":
            raise ValueError("No PAMF student in this study")
        self.net=UnifiedG(self.row,checkpoint)
        return self.net

    def at_step(self,step,total):
        if self.staged:
            set_stage(self.net,step,total)
        return self.arm

    def clean_backward(self,g,ref,student,project,side,batch,cache):
        if student is not None or any(p.requires_grad for p in ref.parameters()):
            raise ValueError("Expected only the fixed original reader")
        if self.anchor:
            anchors.AnchorStudy("AX2").clean_backward(g,ref,None,project,side,batch,cache)

    def check_gradient(self,g):
        super().check_gradient(g)
        if self.extra and g.path.transfer.emit[-1].weight.grad.norm()<=0:
            raise ValueError("No residual transfer gradient")


RUN="20261216-phase1-iq-unified-recovery-wisig-lora-m40-r56"


def run(stage,side,row=None):
    study=UnifiedStudy("UG19" if stage=="smoke" else row)
    first.run(stage,side,study.arm,row=study.row,run_id=RUN,study=study)


if __name__=="__main__":
    first.policy()
    if sys.argv[2]=="wisig":
        import rx_run
        rx_run.bind()
        first.joint.N5_RUN=first.WISIG_PARENT
    run(*sys.argv[1:])
