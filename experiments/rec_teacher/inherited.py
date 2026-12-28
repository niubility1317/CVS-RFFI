"""Warm-start the exact side-specific PGT2. All optional corrections start at zero."""
from pathlib import Path
import importlib.util

import torch
from torch import nn
from torch.nn import functional as F

from common import SIDE, ARMS, N, PROJECT, REF, check, read
from dura_update import reused_map

spec = importlib.util.spec_from_file_location("registered_real_gain",
       Path(__file__).resolve().parents[1]/"pamf_lora_main/dura_real_gain_fusion.py")
real = importlib.util.module_from_spec(spec)
spec.loader.exec_module(real)

RECIPE = ("PGD0",1.04,1.,2.25,.25)
PARENTS = {"wisig":REF.parent/"wisig/PGT2",
           "lora":PROJECT/"runs/20261223-phase1-pagr-lcf-gains-wisig-lora-m96-r01/lora/PGT2"}


def foundation(side, device):
    check(side==SIDE,"cross-side PAGR")
    path = PARENTS[side]
    d = read(path/"frozen.json")
    check((d["side"],d["key"],d["center"],tuple(d["recipe"]),d["steps"],d["packets"],
           d["source_observations"],d["target_reads"],d["U_label_reads"],d["f_updated"],d["parameters"])==
          (side,"PGT2","C0",RECIPE,4800,4800,62400,0,0,False,559019),"wrong parent")
    check(d["parent_key"]=="LCF1" and ("/"+side+"/LCF1/") in d["parent"],"wrong parent lineage")
    from pagr_edit_balance import EditBalance
    net=EditBalance("PGT2",N[side])
    net.load_state_dict(torch.load(path/"final.pt",map_location="cpu",weights_only=True),strict=True)
    check(tuple(net.recipe)==RECIPE and sum(p.numel() for p in net.parameters())==559019,"wrong PAGR")
    return net.to(device).eval().requires_grad_(False)


def rms(x):
    return x.abs().square().mean(-1,keepdim=True).clamp_min(1e-10).sqrt()


class PacketAction:
    """Regularized per-packet estimate, shared across the two DURA consistency stages."""
    def __init__(self, received, prior):
        # Estimate from the current packet only, inside the PAGR observation frame.
        with torch.no_grad():
            y = torch.fft.fft(received.unflatten(1,(8,-1)),norm="ortho")
            p = torch.fft.fft(prior.unflatten(1,(8,-1)),norm="ortho")
            scale = p.abs().square().mean((1,2),keepdim=True).clamp_min(1e-8)
            correction = ((y-p)*p.conj()).mean(1,keepdim=True)/(
                          p.abs().square().mean(1,keepdim=True)+.04*scale)
            self.h = 1+correction/(1+correction.abs())
            residual = y-self.h*p
            power = residual.abs().square().mean((1,2))
            self.variance = (.004+power/scale.flatten()).clamp(.005,.35)[:,None]

    def forward(self,x,h):
        f = torch.fft.fft(x.unflatten(1,(8,-1)),norm="ortho")
        return torch.fft.ifft(f*h,norm="ortho").flatten(1)

    def __call__(self,x):
        return self.forward(x,self.h)

    def adjoint(self,x):
        return self.forward(x,self.h.conj())


class Refinement(nn.Module):
    def __init__(self,side,arm,parent,packet,render):
        super().__init__()
        check(side==SIDE and arm in ARMS and parent.n==N[side],"side/arm")
        self.side,self.arm,self.parent = side,arm,parent
        self.packet,self.render = packet,render
        self.use_real = arm in ("REAL","JOINT","ALL")
        self.use_cg = arm in ("DURA","JOINT","ALL")
        self.read = arm in ("READ","ALL")
        if self.read:
            parent.core.read.requires_grad_(True)
        if arm in ("GAIN","JOINT","READ","ALL"):
            parent.adjust.requires_grad_(True)
        if self.use_real:
            self.spectral = real.RealSpectralGain(N[side]//8)
        if self.use_cg:
            self.blend = nn.Linear(75,2)
            nn.init.zeros_(self.blend.weight)
            nn.init.zeros_(self.blend.bias)

    def parts(self,y):
        # The original model stays in evaluation mode, including while fine-tuning.
        data = self.packet(self.parent,y)
        pg = self.render(data,self.parent.adjust,self.parent.recipe)
        out,vectors,features,_ = data
        # Original TC1 anchor = full edit minus both terminal edit directions.
        tc = out-vectors[:,2]-vectors[:,3]
        obs = tc-vectors[:,1]
        return pg,obs,tc,features

    def refine(self,pg,obs,tc,features):
        real_out = pg
        if self.use_real:
            shape = (len(pg),8,pg.size(1)//8)
            # A signed real gain modifies only the inherited innovation, with no DC edit.
            real_out = pg+self.spectral(obs.reshape(shape),pg.reshape(shape)).flatten(1)
        z = real_out
        if self.use_cg:
            action = PacketAction(obs,pg)
            weights = .5*self.blend(features).tanh()
            for j,prior in enumerate((pg,real_out)):
                back = action.adjoint(obs-action(z))
                candidate = reused_map(action,prior,z,action.variance,back)
                z = z+weights[:,j:j+1]*(candidate-z)
        return z,real_out

    def forward(self,y):
        return self.refine(*self.parts(y))[0]


def create(api,side,arm,device):
    return Refinement(side,arm,foundation(side,device),api.gain.packet,api.render).to(device).eval()


def load_recovery(path,api,side,device):
    from pagr_edit_balance import EditBalance
    state = torch.load(path,map_location="cpu",weights_only=True)
    check(state["side"]==side==SIDE and state["parent"]==str(PARENTS[side]/"final.pt")
          and tuple(state["recipe"])==RECIPE,"wrong deployment")
    net=Refinement(side,state["arm"],EditBalance("PGT2",N[side]).eval().requires_grad_(False),
                   api.gain.packet,api.render)
    net.load_state_dict(state["teacher"],strict=True)
    return net.to(device).eval().requires_grad_(False)
