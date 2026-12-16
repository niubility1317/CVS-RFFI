"""Low-rank physical adapters for the last pointwise convolution of the N5 pyramid."""
import sys
import torch
from torch import nn
from torch.nn import functional as F
import action_run as first
from action_n5 import ActionN5
from branch_run import harder_view
from hard_replay import Replay
from iq_inverse import Residual, power
from observable_run import QualityFilter
from panel import LOW_RANK_ARMS as ARMS

RUN="20261216-phase1-iq-physical-rank-wisig-lora-m32-r46"


def config(row):
    if row not in ARMS:
        raise ValueError("Unknown low-rank study row")
    i=int(row[-1])
    if row.startswith("LR"):
        return row,"uniform"
    return ("AF8","LR0","LR2","LR3")[i//2],("replay","fresh")[i%2]


def physical_targets(trace,n):
    signal,noise=trace[...,11:13].clamp_min(1e-6).unbind(-1)
    q=[signal.log10()/3.,noise.log10()/3.,trace[...,14]/20.,trace[...,15]]
    if n==8:
        h=trace[...,:3].square()+trace[...,3:6].square()
        weight=h/h.sum(-1,True).clamp_min(1e-9)
        delay=trace[...,6:9]
        mean=(delay*weight).sum(-1)
        spread=(weight*(delay-mean.unsqueeze(-1)).square()).sum(-1).sqrt()
        q.extend((weight[...,1:].sum(-1).sqrt(),mean.log1p(),spread.log1p(),
                  100*trace[...,9:11].norm(dim=-1)))
    return torch.stack(q,-1)


class LowRank(nn.Module):
    def __init__(self,rank,fields):
        super().__init__()
        self.rank=rank
        self.fields=fields
        self.down=nn.Conv1d(256,rank,1,bias=False)
        self.up=nn.Conv1d(rank,256,1,bias=False)
        nn.init.zeros_(self.up.weight)
        if fields:
            self.encoder=nn.Sequential(nn.Conv1d(12,96,1),
                *[Residual(96,d) for d in (1,2,4,8)])
            self.estimate=nn.Conv1d(96,fields,1)
            self.route=nn.Conv1d(fields,rank,1)

    def estimate_state(self,y,s):
        if not self.fields:
            return None
        h=self.encoder(QualityFilter.summaries(y,s))
        return self.estimate(h).transpose(1,2)

    def factors(self,q):
        return 1.+.8*self.route(q.transpose(1,2)).tanh()

    def coefficients(self,q,timing,n):
        if q is None:
            return None
        # Only the estimated fields enter the varying part of the rank coefficients.
        v=self.factors(q)
        v=F.interpolate(v,size=n,mode="linear",align_corners=False)
        p=timing.softmax(1)[:,1:2,None] if timing is not None else 0.
        # The N5 prior is aligned, whereas the supervised fields refer to received time.
        v=v+p*(F.pad(v[...,24:],(0,24),mode="replicate")-v)
        return F.avg_pool1d(v,16,16)

    def forward(self,h,coeff):
        low=self.down(h)
        if coeff is not None:
            low=low*coeff
        return self.up(low)


class PhysicalN5(ActionN5):
    def __init__(self,method,checkpoint=None,*,factory=LowRank):
        super().__init__("AF0",checkpoint)
        self.method=method
        self.requires_grad_(False)
        self.path=factory(32 if method=="LR4" else 8,
                          0 if method=="LR0" else 8 if method=="LR5" else 4)

    def optimizer_groups(self):
        params=[self.path.down.weight,self.path.up.weight]
        groups=[dict(params=params,lr=.0006)]
        if self.path.fields:
            groups.append(dict(params=[p for p in self.path.parameters()
                                       if all(p is not x for x in params)],lr=.00018))
        return groups

    def compute(self,y,omit,training,intervene=None):
        z,s,timing=self.base.recover(y,True,omit,None if omit=="repeat" else self.repeat)
        q=None
        plain=None
        if omit!="context":
            adapter=None
            if omit!="path":
                q=self.path.estimate_state(y,s)
                if intervene is not None:
                    q=intervene(q)
                coeff=self.path.coefficients(q,timing,y.size(1))
                adapter=(self.path,coeff)
                if training and self.method=="LR3":
                    with torch.no_grad():
                        plain=self.context(y,z,timing)
            z=self.context(y,z,timing,omit,adapter=adapter)
        return z,s,timing,(q,plain)

    def training_parts(self,y):
        return self.compute(y,"",True)

    def parts(self,y,omit):
        return self.compute(y,omit,False)

    def simulation_loss(self,state,z,x,signal,offset,trace,*,received=None):
        if self.method in ("LR0","LR1"):
            return 0.
        q,plain=state
        target=physical_targets(trace,self.path.fields)
        loss=.12*F.smooth_l1_loss(q,target,beta=.15)
        if self.method=="LR3":
            truth=torch.where(offset[:,None].bool(),x,signal)
            def error(a):
                return power(a-truth).reshape(len(a),-1,64).mean(-1)
            init=error(plain)
            loss=loss+.04*(F.relu(error(z)-init)/(init+.002)).mean()
        return loss


class Study:
    def __init__(self,row):
        self.method,self.strategy=config(row)
        self.arm="AF9" if self.method=="LR6" else "AF8"
        self.alignment=harder_view if self.method=="LR7" else None

    def model(self,arm,checkpoint=None):
        if arm!="AF0":
            raise ValueError("Wrong initialization route")
        if self.method=="AF8":
            return ActionN5(arm,checkpoint)
        return PhysicalN5(self.method,checkpoint)

    def sample(self,mates,nL,side,seed,src):
        return Replay(mates,nL,side,seed,src,self.strategy)

    def at_step(self,step,total):
        return self.arm

    def feedback_steps(self,total):
        return total if self.arm=="AF9" else 0

    def check_gradient(self,g):
        if g.path.up.weight.grad.norm()<=0 or g.path.estimate.weight.grad.norm()<=0:
            raise ValueError("Missing low-rank or simulator gradient")


def run(stage,side,row=None):
    if stage=="smoke":
        row="HR7"
    study=Study(row)
    first.run(stage,side,study.arm,row=row,run_id=RUN,study=study)


if __name__=="__main__":
    first.policy()
    if sys.argv[2]=="wisig":
        import rx_run
        rx_run.bind()
        first.joint.N5_RUN=first.WISIG_PARENT
    run(*sys.argv[1:])
