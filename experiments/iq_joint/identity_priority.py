"""Prioritize paired identity gradients without consulting a reader at deployment."""
import torch
from torch.nn import functional as F
from fingerprint_preserve import margin
from identity_repair import (Editor as Original,Recovery as Base,ARMS as PREVIOUS,
                             physical,gradient,balance,energy)
from panel import PRIORITY_ARMS as ARMS


def first(key):
    if key not in ARMS:
        raise ValueError("Not a priority experiment")
    return key


def config(key):
    i=ARMS.index(first(key))
    return dict(guarded=i>=2,project_conflict=i not in (0,2),
                step_scale=1./32 if i>=5 else 1.,
                rule="keep" if i in (4,6) else "tangent" if i==7 else "both")


class Editor(Original):
    def __init__(self,key):
        super().__init__()
        self.units=config(key)["step_scale"]

    def forward(self,x):
        return self.units*super().forward(x)


class Recovery(Base):
    def __init__(self,key,n):
        super().__init__(PREVIOUS[4],n)
        self.key=first(key)
        self.head=Editor(key)


def no_worse(output,prior,target,scale):
    """Permit identity improvement without forcing every waveform to change."""
    old=energy((prior-target)/scale)
    denom=old+.01
    delta=energy((output-prior)/scale)
    per=((energy((output-target)/scale)-old).relu()+.5*delta)/denom
    a,b=slice(0,24),slice(24,48)
    common=.5*(scale[a]+scale[b])
    new_pair=energy((output[a]-output[b])/common)
    old_pair=energy((prior[a]-prior[b])/common)
    excess=(new_pair-old_pair).relu()/(denom[a]+denom[b])
    return per.mean()+.25*excess.mean()


def inner(a,b):
    return (a.conj()*b).real.sum(1,True)


def remove_conflict(p,g):
    # Real Euclidean gradient in complex coordinates, one projection per packet.
    dot=inner(p,g)
    return p-dot.clamp_max(0.)/inner(g,g).clamp_min(1.e-30)*g


def tangent_gradient(reader,project,x,targets,scale,reference):
    """Local minimum-change correction from the frozen, differentiable logit gap."""
    _,_,_,label,aim,weight,kind=targets
    weights=balance(kind)*weight
    gradients=[]
    loss=x.real.new_zeros(())
    for pos in range(0,len(x),25):
        sl=slice(pos,pos+25)
        with torch.enable_grad():
            u=x[sl].detach().requires_grad_(True)
            logits=reader(project(u))[0]
            gap=margin(logits,label[sl])
            jac=torch.autograd.grad(gap.sum(),u)[0]
        short=(aim[sl]-gap.detach()).relu()
        # Ridge damping grows as the proposed step exceeds the paired error.
        budget=inner(reference[sl],reference[sl])+.01*x.size(1)*scale[sl].square()
        step=short[:,None]*jac/(inner(jac,jac)+short[:,None].square()/budget+1.e-12)
        # Gradient of a detached, scale-normalized IQ target at x+step.
        gradients.append(-2*step*weights[sl,None]/budget)
        loss+=(weights[sl]*F.smooth_l1_loss(short,torch.zeros_like(short),reduction="none")).sum()
    return loss,torch.cat(gradients)


def step(net,data,ix,cfg,reader,project):
    inputs,scale,goal=[data[i].index_select(0,ix).cuda() for i in (0,1,3)]
    targets=[t.index_select(0,ix).cuda() for t in data[4:]]
    z=inputs[:,1]*scale
    proposed=z+scale*net(inputs)
    loss=(no_worse if cfg["guarded"] else physical)(proposed,z,goal,scale)
    if cfg["rule"]=="tangent":
        value,g=tangent_gradient(reader,project,proposed,targets,scale,z-goal)
    else:
        value,g=gradient(cfg["rule"],reader,project,proposed,targets)
    p=torch.autograd.grad(loss,proposed)[0]
    pg=inner(p,g)
    corrected=remove_conflict(p,g) if cfg["project_conflict"] else p
    joint=corrected+g
    proposed.backward(joint)
    with torch.no_grad():
        g2=inner(g,g)
        active=g2>0
        opposed=(pg<0)&active
        tolerance=1.e-6*(g2+(inner(p,p)*g2).sqrt())
        adverse=(inner(joint,g)<-tolerance)&active
        return torch.stack((loss.detach(),value,p.norm(),g.norm(),active.float().mean(),
                            opposed.float().mean(),adverse.float().mean(),
                            (energy((proposed-z)/scale)).sqrt().mean()))
