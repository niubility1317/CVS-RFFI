"""Physically pruned cycle encoder and one shared spectral/time/output editor."""
import copy

import torch
from torch import nn
from torch.nn import functional as F

import lcd6_shared as old
from cycle_posterior import CyclePosterior
from fingerprint_preserve import margin
from iq_inverse import delay, gradient
from panel import SFX5_MOBILE_ARMS as KEYS
from sample_field import rms
from sfx5_asym import core, selection
from twin_residual import tokens
from bindings import forward

# Same shape at a given depth across both datasets. No dataset-dependent choices.
# Depth, shared edit features, final identity protection.
CONFIG = dict(zip(KEYS, ((4,False,False),(4,True,False),(4,True,True),(2,True,True)), strict=True))
RANK = 8
WIDTH = 64


class Mix(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.norm = nn.LayerNorm(WIDTH)
        self.local = nn.Conv1d(WIDTH,WIDTH,5,padding=2*d,dilation=d,groups=WIDTH)
        self.gate = nn.Linear(3*WIDTH,2*WIDTH)
        self.out = nn.Linear(WIDTH,WIDTH)

    def forward(self,h):
        x = self.norm(h)
        y = self.local(x.transpose(1,2)).transpose(1,2)
        common = x.reshape(len(x),-1,16,WIDTH).mean(1,True).expand(-1,x.size(1)//16,-1,-1)
        u = self.gate(torch.cat((x,y,common.reshape_as(x)),2))
        return h+self.out(F.glu(u,dim=2))


def compact_cycle(n,depth):
    base = CyclePosterior("CP3",n)
    base.basis = base.basis[:RANK].clone()
    base.eigen = base.eigen[:RANK].clone()
    base.layers = nn.ModuleList([base.layers[i] for i in indices(depth)])
    for layer in base.layers:
        layer.local[1] = nn.Conv2d(128,64,(3,5),padding=(1,2),groups=8)
        layer.local[3] = nn.Conv2d(64,128,1)
        layer.mlp[1] = nn.Conv2d(128,96,1)
        layer.mlp[3] = nn.Conv2d(96,128,1)
    return base


def indices(depth):
    return (0,1,4,5) if depth==4 else (0,5)


class Mobile(nn.Module):
    def __init__(self,key,n):
        super().__init__()
        self.encoder = compact_cycle(n,CONFIG[key][0])
        self.edit = nn.Sequential(nn.Linear(5*32+11,WIDTH),Mix(1),Mix(4),Mix(8),nn.LayerNorm(WIDTH))
        self.corrections = nn.Linear(WIDTH,3*32)
        nn.init.zeros_(self.corrections.weight)
        nn.init.zeros_(self.corrections.bias)

    def details(self,y):
        z,_,logits,state = self.encoder(y,aux=True)
        p = logits.softmax(1)
        raw = y/rms(y)
        aligned = raw+p[:,2:3]*(delay(raw,-24)-raw)
        scale = rms(z)
        u = z/scale
        local = tokens(torch.stack((u,raw,aligned,aligned-u,gradient(u)),1))
        features = torch.cat((p,state),1)[:,None].expand(-1,local.size(1),-1)
        h = self.edit(torch.cat((local,features),2))
        changes = old.decode(self.corrections(h),3)
        strength = old.orientation(y,z.detach())[0]
        a = torch.stack((1-strength,strength,torch.ones_like(strength)),1)
        edits = changes * a * (.065*scale*(1.-p[:,:1]))[:,None]
        return z+edits.sum(1), z, edits, h

    def forward(self,y):
        return self.details(y)[0]


@torch.no_grad()
def initialize(teacher,key,n,grams):
    # Materialize only retained weights. Refit the output projection of each
    # reduced MLP or grouped local convolution before distillation.
    student = Mobile(key,n)
    base = student.encoder
    trained = core(teacher).tc.prior.cycle
    for field in ("front","timing","channel","encoder","decode"):
        getattr(base,field).load_state_dict(getattr(trained,field).state_dict())
    base.basis.copy_(trained.basis[:RANK])
    base.eigen.copy_(trained.eigen[:RANK])
    for layer,i in zip(base.layers,indices(CONFIG[key][0]),strict=True):
        parent = copy.deepcopy(trained.layers[i]).cpu()
        for j,(block,kind,keep) in enumerate(((parent.mlp,0,96),(parent.local,8,64))):
            p,q = block[1],block[3]
            sel,project = selection(grams[2*i+j],q.weight.flatten(1),keep,kind)
            cut = layer.mlp if j==0 else layer.local
            cut[1].weight.copy_(p.weight[sel])
            cut[1].bias.copy_(p.bias[sel])
            cut[3].weight.copy_(project[:,:-1].reshape_as(cut[3].weight))
            cut[3].bias.copy_(q.bias+project[:,-1])
            block[1],block[3] = cut[1],cut[3]
        layer.load_state_dict(parent.state_dict())
    return student


@torch.no_grad()
def targets(teacher,y):
    lib = core(teacher)
    seen = {}
    def observe(module,args,out):
        z,f = out
        seen["z"] = z
        seen["fused"] = f[:,-1]
    def shared(module,args,out):
        seen["features"] = args[0].reshape(len(y),16,-1,128).mean(2)
        seen["delta"] = old.decode(out,2)
    handles = [lib.register_forward_hook(observe),lib.net.branches.register_forward_hook(shared)]
    try:
        final = teacher(y)
    finally:
        for hook in handles:
            hook.remove()
    anchor = seen["z"]
    p = old.orientation(y,anchor)[0]
    delta = .025*rms(anchor)[:,None]*seen["delta"]*torch.stack((1-p,p),1)
    # Guard this replay against changes to the SFX5 edit convention.
    torch.testing.assert_close(anchor+delta.sum(1),seen["fused"],atol=2.e-5,rtol=2.e-5)
    return dict(final=final,z=anchor,edits=delta,features=seen["features"])


def phase_fit(target, pred):
    # A common complex phase only. No cross-packet fitting or test-time reference.
    with torch.no_grad():
        c = (pred*target.conj()).mean(-1,True)
        return target*(c/c.abs().clamp_min(1.e-8))


def loss(net,key,adapter,batch,reader,transform,side,guided):
    y,clean,target = batch["y"],batch["clean"],batch["final"]
    out,z,edits,h = net.details(y)
    scale = rms(target)
    def relative(x,t):
        return ((x-phase_fit(t,x))/scale).abs().square().mean()
    wave = relative(out,target)
    anchor = relative(z,batch["z"])
    truth = relative(out/rms(out)*scale,clean/rms(clean)*scale)
    feat = edit = risk = injury = wave.new_zeros(())
    if CONFIG[key][1]:
        hidden = adapter(h.reshape(len(h),16,-1,WIDTH).mean(2))
        feat = F.smooth_l1_loss(hidden,batch["features"])
        desired = batch["edits"]
        turn = (z.detach()*batch["z"].conj()).mean(-1,True)
        desired = desired*(turn/turn.abs().clamp_min(1.e-8))[:,None]
        edit = ((edits[:,:2]-desired).abs().square().mean((1,2)) /
               (desired.abs().square().mean((1,2))+(.008*scale.flatten()).square())).mean()
    if guided:
        def read(signal):
            return forward(reader,transform(signal),side)[0]
        with torch.no_grad():
            prob,labels = read(clean).softmax(1).max(1)
            mt = margin(read(target),labels)
            x,y2 = (mt[:48]>0).chunk(2)
            unstable = F.pad((x!=y2).float().repeat(2),(0,4))
        ms = margin(read(out),labels)
        risk = (prob*(1.+unstable)*F.softplus(-ms)).mean()
        injury = (prob*(mt>0)*F.relu(mt.clamp(0.,2.)-ms-.03)).mean()
    total = wave + .35*anchor + .12*truth + .012*edit + .05*feat + .045*risk + .035*injury
    return total,torch.stack((total,wave,anchor,truth,edit,feat,risk,injury)).detach()


def size(model):
    state = model.state_dict()
    return dict(parameters=sum(t.numel() for t in model.parameters()),
                real_scalars=sum(t.numel()*(2 if t.is_complex() else 1) for t in state.values()),
                state_bytes=sum(t.numel()*t.element_size() for t in state.values()))
