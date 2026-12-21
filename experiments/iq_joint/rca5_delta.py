"""Activation-weighted distillation of differences from a common linear map."""
import torch
from torch import nn
from torch.nn import functional as F

from panel import RCA_DELTA_ARMS as KEYS
import dcr4_rank as source


PLANS = dict(zip(KEYS, [(r,0) for r in (40,32,24,16,12,8,4,1)] +
                 [(r,m) for m in (40,20,8) for r in (24,12,4,1)], strict=True))


def families(model):
    lib = model.base.parent.library
    for i in range(4):
        for j in (0,2):
            yield f"head.{i}.{j}", None, [(h.blocks[i].mix,j) for h in lib.heads]
    p = lib.base.base.tc.prior
    for i,(base,student) in enumerate(zip(p.cycle.layers,p.modes.layers,strict=True)):
        for name in ("qkv","project","local.3","mlp.1","mlp.3"):
            path,_,leaf = name.rpartition(".")
            module = student.get_submodule(path) if path else student
            yield f"tc.{i}.{name}", base.get_submodule(name), [(module,leaf)]


def original(slot):
    return getattr(slot[0],str(slot[1]))


def shared(base,slots):
    if base is not None:
        return base
    weight = torch.stack([original(s).weight for s in slots]).mean(0)
    out = nn.Linear(weight.size(1),weight.size(0),bias=False,device=weight.device)
    out.weight.copy_(weight)
    return out


def difference(layer,ref):
    return (layer.weight-ref.weight).flatten(1)


class Moments:
    def __init__(self,delta):
        self.delta = delta
        self.count = 0
        self.sum = 0
        self.gram = 0

    def __call__(self,layer,args):
        x = args[0]
        if isinstance(layer,nn.Conv2d):
            x = x.movedim(1,-1)
        x = x.reshape(-1,x.size(-1))
        # Spread samples over the entire burst batch, without using any labels.
        if len(x)>1024:
            x = x[torch.arange(1024,device=x.device)*len(x)//1024]
        u = F.linear(x,self.delta)
        self.sum = self.sum+x.double().sum(0)
        self.gram = self.gram+u.double().T@u.double()
        self.count += len(x)

    def finish(self):
        if self.count<2:
            raise ValueError("Missing source activations")
        x = self.sum/self.count
        v = self.delta.double()@x
        cov = self.gram/self.count-torch.outer(v,v)
        _,u = torch.linalg.eigh(cov)
        return x.float().cpu(),u.flip(1).float().cpu()


@torch.no_grad()
def calibrate(model,y):
    values,handles = {},[]
    try:
        for name,base,slots in families(model):
            ref = shared(base,slots)
            for i,slot in enumerate(slots):
                layer = original(slot)
                hook = Moments(difference(layer,ref))
                values[name,i] = hook
                handles.append(layer.register_forward_pre_hook(hook))
        for j,x in enumerate(y.split(16)):
            if not model(x).isfinite().all():
                raise ValueError("Nonfinite teacher")
            if j%10==0:
                print("SOURCE",j,len(y),flush=True)
    finally:
        for handle in handles:
            handle.remove()
    return {k:h.finish() for k,h in values.items()}


class Delta(nn.Module):
    def __init__(self,layer,ref,rank,fit):
        super().__init__()
        self.common = ref
        self.spatial = isinstance(layer,nn.Conv2d)
        delta = difference(layer,ref)
        self.down = nn.Parameter(delta.new_empty(rank,delta.size(1)))
        self.up = nn.Parameter(delta.new_empty(delta.size(0),rank))
        self.bias = nn.Parameter(torch.zeros_like(layer.bias))
        if fit is not None:
            center,axes = fit
            self.up.copy_(axes[:,:rank])
            self.down.copy_(self.up.T@delta)
            self.bias.copy_(layer.bias+(delta-self.up@self.down)@center)

    def forward(self,x):
        # Keep separate factors at inference, including for the pointwise convolutions.
        if self.spatial:
            part = F.conv2d(x,self.down[:,:,None,None])
            return F.conv2d(x,self.common.weight,self.bias)+F.conv2d(part,self.up[:,:,None,None])
        return F.linear(x,self.common.weight,self.bias)+F.linear(F.linear(x,self.down),self.up)


@torch.no_grad()
def compress(model,key,fit=None):
    r,m = PLANS[key]
    for name,base,slots in families(model):
        if base is not None and not m:
            continue
        ref = shared(base,slots)
        rank = m if base is not None else (r if name.endswith(".0") else max(1,r//2))
        for i,slot in enumerate(slots):
            old = original(slot)
            replace = Delta(old,ref,rank,None if fit is None else fit[name,i])
            setattr(slot[0],str(slot[1]),replace)
    return model.eval().requires_grad_(False)


def build(key,n):
    return compress(source.build("RCA5","ECA3",n),key)
