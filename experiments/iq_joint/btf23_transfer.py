"""Direct BTF23 students. Distil missing TC1 terms into the existing editor stem."""
import torch
from torch import nn
from torch.nn import functional as F

import lcd6_shared as shared
import sfx5_asym as asym
from panel import BTF_TRANSFER_ARMS as KEYS
from rca5_field_bridge import FieldBridge

PARENT = "BTF23"
CONFIG = dict(zip(KEYS,(
    (omit,axial,stem,mix)
    for omit in ("none","modes","wave","both")
    for axial in (False,True)
    for stem,mix in ((80,112),(48,64),(24,32))
),strict=True))


def group_keys(group):
    if group not in range(8):
        raise ValueError("Invalid TC1 transfer group")
    return KEYS[group*3:group*3+3]


def pairs(net):
    for unit in (net.prior.cycle,net.prior.modes):
        for block in unit.layers:
            yield block.mlp,1,3,0
            yield block.local,1,3,8
    for kind,stack in enumerate((net.edit.stem,net.edit.combine),2):
        for block in stack:
            if hasattr(block,"gate"):
                yield block,"gate","out",kind


@torch.no_grad()
def calibrate(net,batches):
    # One stream of same-side unlabeled observations for all fits. Project
    # both normalized departures from the phase-tied cycle term at once.
    gram = torch.zeros(193,193,dtype=torch.float64,device=net.prior.coef.device)

    def observe(y):
        a,t,w,logits,state = net.prior.represent(y,details=True)
        h = net.edit.encode(y,a,t[:,0],logits,state)
        z = shared.anchor(net.value,net.prior.coef,y,a,t,w,logits,state)
        net.edit.edit(h,y,a,z)
        residual = (t[:,1:]-t[:,:1])/shared.rms(a)[:,None]
        targets = torch.view_as_real(residual.reshape(len(y),2,-1,16)).transpose(1,2).flatten(2)
        inputs = F.pad(h,(0,1),value=1.)*(1-logits.softmax(1)[:,:1])[:,None]
        joint = torch.cat((inputs,targets),2).flatten(0,1)
        gram.add_((joint.T@joint).double())

    moments = asym.collect(net,batches,pairs=list(pairs(net)),observe=observe)
    if not gram.isfinite().all() or gram[128,128]<=0:
        raise ValueError("Invalid transfer moments")
    gram = gram.cpu()
    g = gram[:129,:129]
    ridge = g.diag().mean()*1.e-4
    readout = torch.linalg.solve(g+ridge*torch.eye(129,dtype=g.dtype),gram[:129,129:]).T.float()
    if not readout.isfinite().all():
        raise ValueError("Nonfinite regression")
    return dict(moments=moments,readout=readout)


class Transfer(FieldBridge):
    @torch.no_grad()
    def __init__(self,k,n,weights=None,fit=None):
        super().__init__(PARENT,n)
        if (weights is None)!=(fit is None):
            raise ValueError("A real transfer requires the parent and its calibration")
        if weights is not None:
            self.load_state_dict(weights,strict=True)
        self.plan = CONFIG[k]
        omit,axial,stem,mix = self.plan
        selected = list(pairs(self))
        moments = fit["moments"] if fit is not None else None
        if not axial:
            ids = [i for i,r in enumerate(selected) if r[-1] in (2,3)]
            selected = [selected[i] for i in ids]
            if moments is not None:
                moments = [moments[i] for i in ids]
        asym.prune(self,None,moments,pairs=selected,widths={0:96,8:64,2:stem,3:mix})
        self.missing = tuple(i for i,name in enumerate(("wave","modes")) if omit in (name,"both"))
        if self.missing:
            self.terms = nn.Linear(128,32*len(self.missing))
            if fit is not None:
                matrix = fit["readout"].reshape(2,32,129)[list(self.missing)].flatten(0,1)
                self.terms.weight.copy_(matrix[:,:128])
                self.terms.bias.copy_(matrix[:,128])
            for i in self.missing:
                delattr(self.prior,("wave","modes")[i])
        self.eval().requires_grad_(False)

    def retained(self,y):
        a,cp,w,logits,state = shared.retain(self.prior,y)
        clean,_,shift = logits.softmax(1).split(1,1)
        real = {}
        for i,name in enumerate(("wave","modes")):
            if i not in self.missing:
                aligned,c = shared.phase_tie(a,getattr(self.prior,name)(y),shift)
                real[i] = (1.-clean)*c*(aligned-a)
        return a,cp,w,logits,state,real

    def transfer(self,y,retained):
        a,cp,w,logits,state,real = retained
        h = self.edit.encode(y,a,cp,logits,state)
        terms = dict(real)
        if self.missing:
            delta = shared.decode(self.terms(h),len(self.missing))
            scale = (1.-logits.softmax(1)[:,:1])*shared.rms(a)
            for j,i in enumerate(self.missing):
                terms[i] = cp+scale*delta[:,j]
        t = torch.stack((cp,terms[0],terms[1]),1)
        z = shared.anchor(self.value,self.prior.coef,y,a,t,w,logits,state)
        edits,v = self.edit.edit(h,y,a,z)
        p = shared.orientation(y,z)[0]
        fused = z+(1.-p)*edits[:,0]+p*edits[:,1]
        return dict(base=a,cp=cp,logits=logits,cycle=a+cp,tc=z,edited=fused,
                    features=v.reshape(len(y),16,-1,128).mean(2))

    def prefix(self,y):
        return self.transfer(y,self.retained(y))


@torch.no_grad()
def grouped(models,y):
    first = next(iter(models.values()))
    if any(net.plan!=CONFIG[k] or net.plan[:2]!=first.plan[:2] for k,net in models.items()):
        raise ValueError("Incompatible shared prefix")
    retained = first.retained(y)
    return {k:v.finish(y,v.transfer(y,retained))[0] for k,v in models.items()}
