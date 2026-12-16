"""Received-frame residual actions and separately supervised packet/local noise."""
import sys
import torch
from torch import nn
from torch.nn import functional as F

import action_run as first
from centered_run import CenteredRank
from iq_inverse import Residual, power, delay, gradient, iq
from observable_run import QualityFilter
from panel import NOISE_ACTION_ARMS as ARMS
from physical_rank_run import PhysicalN5, Study, physical_targets
from repeat_fusion import repeated_reference, PERIOD

RUN="20261216-phase1-iq-local-noise-action-wisig-lora-m32-r50"


def centered(x):
    return x-x.mean(1,keepdim=True)


def oracle_fraction(local,truth):
    """A single, bounded least-squares shrinkage factor per physical observation."""
    with torch.no_grad():
        return ((local*centered(truth)).sum(1,keepdim=True)/
                local.square().sum(1,keepdim=True).clamp_min(1.e-8)).clamp(0,1)


def frame_energy(a,block):
    return power(a).reshape(len(a),-1,block).mean(-1)


@torch.no_grad()
def projected_action(directions,residual,cap):
    # Fit real gains on 16 received IQ points. Compare reconstructed corrections
    # instead of individual coefficients because candidate directions can coincide.
    b,k,n=directions.shape
    x=torch.view_as_real(directions.reshape(b,k,-1,16)).flatten(-2).transpose(1,2)
    y=torch.view_as_real(residual.reshape(b,-1,16)).flatten(-2).unsqueeze(-1)
    gram=x@x.transpose(-1,-2)
    damp=.06*gram.diagonal(dim1=-2,dim2=-1)+.0001
    a=torch.linalg.solve_ex(gram+torch.diag_embed(damp),x@y)[0].squeeze(-1)
    a=torch.maximum(-cap,torch.minimum(cap,a))
    return (directions*a.transpose(1,2).repeat_interleave(16,dim=2)).sum(1)


class ReceiverActions(nn.Module):
    def __init__(self):
        super().__init__()
        # Four IQ streams folded into groups of four samples, plus physical fields.
        self.body=nn.Sequential(nn.Conv1d(36,64,1),*[Residual(64,d) for d in (1,2,4,8)])
        self.head=nn.Conv1d(64,4,1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.register_buffer("cap",torch.tensor([.45,.25,.35,.12]))

    def forward(self,y,s,q):
        r=y-s
        echo=repeated_reference(s,PERIOD[int(y.size(1))])[0]-s
        grad=gradient(s)
        basis=torch.stack((r,1j*r,echo,grad),1)
        parts=torch.cat([iq(v) for v in (y,s,r,grad)],1)
        folded=parts.reshape(len(y),8,-1,4).transpose(-1,-2).flatten(1,2)
        fields=F.interpolate(q.transpose(1,2),size=folded.size(2),mode="linear",align_corners=False)
        h=self.body(torch.cat((folded,fields),1))
        gain=self.head(h).tanh()*self.cap[None,:,None]
        gain=F.interpolate(gain,size=y.size(1),mode="linear",align_corners=False)
        return (basis*gain).sum(1),basis


class LocalRank(CenteredRank):
    def __init__(self,rank,fields,version):
        super().__init__(rank,fields,split=False,attenuate=False)
        self.version=version
        if version!=7:
            self.actions=ReceiverActions()
        if version>=4:
            self.local=nn.Conv1d(96,1,1)
        if version>=5:
            self.fraction=nn.Linear(96,1)

    def states(self,y,s):
        h=self.encoder(QualityFilter.summaries(y,s))
        q=self.estimate(h).transpose(1,2)
        if self.version<3:
            return q,None
        mu=q[...,1].mean(1,keepdim=True)
        if self.version==3:
            n=mu.expand_as(q[...,1])
            parts=None
        else:
            d=centered(self.local(h).squeeze(1))
            rho=self.fraction(h.mean(2)).sigmoid() if self.version>=5 else torch.ones_like(mu)
            n=mu+rho*d
            parts=(mu,d,rho)
        return torch.cat((q[...,:1],n.unsqueeze(-1),q[...,2:]),-1),parts


class LocalN5(PhysicalN5):
    def __init__(self,row,checkpoint=None):
        if row not in ARMS:
            raise ValueError("Unknown local action")
        version=ARMS.index(row)//2
        super().__init__("LR2",checkpoint,factory=lambda r,f:LocalRank(r,f,version))
        self.version=version

    def compute(self,y,omit,training,intervene=None):
        z,s,timing=self.base.recover(y,True,omit,None if omit=="repeat" else self.repeat)
        adapter=state=None
        if omit not in ("context","path"):
            q,fields=self.path.states(y,s)
            if intervene is not None:
                q=intervene(q)
            if omit!="rank":
                adapter=(self.path,self.path.coefficients(q,timing,y.size(1)))
            delta=basis=None
            if self.version!=7 and omit!="actions":
                delta,basis=self.path.actions(y,s,q)
                if hasattr(self.path,"transfer") and omit!="transfer":
                    delta=delta+self.path.transfer(y,s+delta,q)
                # The branch predicts a RECEIVED-frame correction. Shift exactly
                # once on the aligned path and leave the denoising output unshifted.
                p=timing.softmax(1)[:,1:] if timing is not None else 0.
                z=z+delta+p*(delay(delta,-24)-delta)
            if training:
                state=(q,fields,delta,basis,s)
            if delta is not None:
                s=s+delta
        if omit!="context":
            z=self.context(y,z,timing,omit,adapter=adapter)
        return z,s,timing,state

    def simulation_loss(self,state,z,x,signal,offset,trace,*,received):
        q,parts,delta,basis,initial=state
        target=physical_targets(trace,4)
        def dist(a,b):
            return F.smooth_l1_loss(a,b,beta=.15)
        if parts is None:
            loss=.12*dist(q,target)
        else:
            mu,d,rho=parts
            n=target[...,1]
            terms=[dist(mu,n.mean(1,keepdim=True)),dist(d,centered(n)),dist(q[...,1],n)]
            if self.version>=6:
                terms.append(dist(rho,oracle_fraction(d,n)))
            loss=.09*dist(q[...,[0,2,3]],target[...,[0,2,3]])+.03*sum(terms)/len(terms)
        if self.version in (0,7):
            return loss
        noise=received-signal
        predicted_noise=received-initial-delta
        norm=frame_energy(noise,64)+.002
        loss=loss+.04*(frame_energy(predicted_noise-noise,64)/norm).mean()
        if self.version>=2:
            desired=projected_action(basis,signal-initial,self.path.actions.cap)
            loss=loss+.04*(frame_energy(delta-desired,64)/norm).mean()
        return loss


class LocalStudy(Study):
    def __init__(self,row):
        if row not in ARMS:
            raise ValueError(row)
        self.row=row
        self.strategy="fresh" if ARMS.index(row)%2 else "uniform"
        self.arm="AF8"
        self.alignment=None

    def model(self,arm,checkpoint=None):
        if arm!="AF0":
            raise ValueError("Expected native N5")
        return LocalN5(self.row,checkpoint)

    def check_gradient(self,g):
        super().check_gradient(g)
        if g.version!=7 and g.path.actions.head.weight.grad.norm()<=0:
            raise ValueError("No received-frame action gradient")
        if g.version>=5 and g.path.fraction.weight.grad.norm()<=0:
            raise ValueError("No local shrinkage gradient")


def run(stage,side,row=None):
    if stage=="smoke":
        row="NA13"
    study=LocalStudy(row)
    first.run(stage,side,study.arm,row=row,run_id=RUN,study=study)


if __name__=="__main__":
    first.policy()
    if sys.argv[2]=="wisig":
        import rx_run
        rx_run.bind()
        first.joint.N5_RUN=first.WISIG_PARENT
    run(*sys.argv[1:])
