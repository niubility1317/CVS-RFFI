"""Separate shared and conditional low-rank directions, then supervise noise scaling."""
import math
import sys
import torch
from torch import nn
from torch.nn import functional as F
import action_run as first
from physical_rank_run import LowRank, PhysicalN5, Study, physical_targets
from panel import CENTERED_ARMS as ARMS

RUN="20261216-phase1-iq-centered-adapters-wisig-lora-m16-r48"


class CenteredRank(LowRank):
    def __init__(self,rank,fields,*,split,attenuate):
        super().__init__(rank,fields)
        self.split=split
        self.attenuate=attenuate
        if split:
            original=self.route
            self.route=nn.Conv1d(fields,rank//2,1)
            with torch.no_grad():
                self.route.weight.copy_(original.weight[rank//2:])
                self.route.bias.copy_(original.bias[rank//2:])

    def factors(self,q):
        signal,noise,agc,blocked=q.unbind(-1)
        zero=torch.stack((signal,torch.full_like(noise,-2.),torch.zeros_like(agc),
                          torch.zeros_like(blocked)),-1)
        dynamic=.8*(self.route(q.transpose(1,2)).tanh()-self.route(zero.transpose(1,2)).tanh())
        if self.attenuate:
            # Power estimates are log10(power)/3. At -20 dB N/S this factor is .5.
            fraction=torch.sigmoid(math.log(10.)*(3*(noise-signal)+2))
            dynamic=dynamic*fraction[:,None]
        if self.split:
            return torch.cat((torch.ones_like(dynamic),dynamic),1)
        return dynamic


def weaker(received,signal,trace):
    # Derived training pair at the SAME gain and the SAME underlying channel.
    scaled=trace.clone()
    scaled[...,12]*=.25
    return signal+.5*(received-signal),scaled


class CalibratedN5(PhysicalN5):
    def __init__(self,row,checkpoint=None):
        i=int(row[-1])
        def adapter(rank,fields):
            return CenteredRank(rank,fields,split=i>=2,attenuate=i>=6)
        super().__init__("LR2",checkpoint,factory=adapter)
        self.pair_dose=i>=4

    def simulation_loss(self,state,z,x,signal,offset,trace,*,received):
        if not self.pair_dose:
            return super().simulation_loss(state,z,x,signal,offset,trace,received=received)
        pred=state[0]
        with torch.no_grad():
            weak,labels=weaker(received,signal,trace)
            _,denoised,_=self.base.recover(weak,True,"",self.repeat)
            full_target=physical_targets(trace,4)
            weak_target=physical_targets(labels,4)
        weak_pred=self.path.estimate_state(weak,denoised)
        def dist(v,t):
            return F.smooth_l1_loss(v,t,beta=.15)
        return (.06*dist(pred,full_target)+.03*dist(weak_pred,weak_target)
                +.03*dist(pred-weak_pred,full_target-weak_target))


class CenteredStudy(Study):
    def __init__(self,row):
        if row not in ARMS:
            raise ValueError("Unknown centered rank row")
        self.row=row
        self.strategy="fresh" if int(row[-1])%2 else "uniform"
        self.arm="AF8"
        self.alignment=None

    def model(self,arm,checkpoint=None):
        if arm!="AF0":
            raise ValueError("Wrong N5 structure")
        return CalibratedN5(self.row,checkpoint)


def run(stage,side,row=None):
    if stage=="smoke":
        row="DC7"
    settings=CenteredStudy(row)
    first.run(stage,side,settings.arm,row=row,run_id=RUN,study=settings)


if __name__=="__main__":
    first.policy()
    if sys.argv[2]=="wisig":
        import rx_run
        rx_run.bind()
        first.joint.N5_RUN=first.WISIG_PARENT
    run(*sys.argv[1:])
