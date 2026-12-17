"""Counterfactual costs of changing spectral magnitude and orientation separately."""
import torch
from torch import nn

from band_space import norm,spectral,waveform
from coherent_consensus import phase_tie
from iq_inverse import delay,power
from packet_metric import MetricInverse
from panel import ACTION_SURFACE_ARMS as ARMS
from risk_field import FoldLinear,FOLDS

NACTIONS=9
FEATURES=24


def grid():
    return torch.cartesian_prod(torch.tensor([0.,.5,1.]),torch.tensor([0.,.5,1.]))


def per_band(v):
    return power(v).mean((1,3))


def chart(prior,y):
    a,terms,w,logits,state=prior.represent(y,details=True)
    z=prior.apply_coef(a,terms,w@prior.coef)
    clean,_,shift=logits.softmax(1).split(1,1)
    raw=phase_tie(a,y+shift*(delay(y,-24)-y),shift)[0]
    left,right,obs=spectral(a),spectral(z),spectral(raw)
    na,nb=norm(left),norm(right)
    u,v=left/na,right/nb
    angle=(u*v.conj()).sum(-1)
    values=[per_band(x).clamp_min(1.e-8).log()/6. for x in
            (left,right,right-left,obs-left,obs-right,*spectral(terms).unbind(1))]
    radial=(nb.log()-na.log()).squeeze(-1)
    values.extend((radial.mean(1),radial.square().mean(1).sqrt(),
                   angle.real.mean(1),angle.imag.mean(1),angle.real.std(1,unbiased=False),
                   angle.imag.std(1,unbiased=False)))
    scene=torch.cat((state,clean,shift),1)
    features=torch.cat((torch.stack(values,-1),scene[:,None].expand(-1,16,-1)),2)
    return a,z,(u,v,na,nb),features


def move(frame,steps):
    u,v,na,nb=frame
    r,t=steps[:,None,:,0:1],steps[:,None,:,1:2]
    d=(1-t)*u+t*v
    # When two directions cancel exactly, retain the anchor orientation.
    d=torch.where(norm(d)>1.e-6,d/norm(d),u)
    return d*((1-r)*na+r*nb)


def normalized_cost(x,floor):
    least=x.amin(-1,keepdim=True)
    return (x-least)/(x.amax(-1,keepdim=True)-least+floor)


class Surface(nn.Module):
    def __init__(self,key):
        super().__init__()
        if key not in ARMS:
            raise ValueError("Unknown response surface")
        i=ARMS.index(key)
        self.guided=bool(i%2)
        self.tied=i<2
        self.local=i>=4
        self.robust=i>=6
        self.register_buffer("actions",grid())
        self.head=nn.Sequential(FoldLinear(3*FEATURES,80),nn.SiLU(),FoldLinear(80,80),
                                nn.SiLU(),FoldLinear(80,2*NACTIONS+2))

    def forward(self,features):
        avg=features.mean(1,True)
        std=features.std(1,unbiased=False,keepdim=True)
        x=features if self.local else avg
        context=torch.cat((x,avg.expand_as(x),std.expand_as(x)),2)
        m=context.flatten(0,1)[None].expand(FOLDS,-1,-1)
        y=self.head(m).reshape(FOLDS,len(x),x.size(1),-1)
        a,b,n,r=y.split((NACTIONS,NACTIONS,1,1),-1)
        # The frozen-reader comparison is global. Do not impute local identity labels.
        return a.sigmoid(),b.mean(2,True).sigmoid(),n,r.sigmoid()

    def choose(self,out):
        phys,teacher,_,risk=out
        values=phys if not self.guided else .4*phys+.6*teacher
        costs=values.mean(0)
        if self.robust:
            # Require support across all five independently trained heads.
            uncertainty=values.std(0,unbiased=False)
            scale=self.actions.square().mean(-1)
            costs=costs+uncertainty+.25*risk.mean(0)*scale
        if self.tied:
            invalid=self.actions[:,0]!=self.actions[:,1]
            costs=costs.masked_fill(invalid,100.)
        distribution=(-costs/.07).softmax(-1)
        return distribution@self.actions


def objective(model,out,labels,rx):
    local,whole,identity,noise,damage=labels
    phys,teacher,n,r=out
    desired=local if model.local else whole
    if not model.local:
        noise=noise.mean(1,True)
        damage=damage.mean(1,True)
    per=(phys-desired).square().mean((2,3))
    if model.guided:
        per=per+(teacher-identity).square().mean((2,3))
    per=per+.08*(n-noise).square().mean((2,3))+.1*(r-damage).square().mean((2,3))
    keep=rx[None,:]!=torch.arange(FOLDS,device=rx.device)[:,None]
    return ((per*keep).sum(1)/keep.sum(1)).mean()


class SurfaceInverse(nn.Module):
    def __init__(self,key,n,prior=None):
        super().__init__()
        self.prior=MetricInverse("PM0",n) if prior is None else prior
        self.prior.eval().requires_grad_(False)
        self.surface=Surface(key)

    def source_omissions(self):
        return ["raw","full","reference","endpoint","energy_only","direction_only"]

    def forward(self,y,*,omit=""):
        a,z,frame,features=chart(self.prior,y)
        if omit=="reference":
            return a
        if omit=="endpoint":
            return z
        steps=self.surface.choose(self.surface(features))
        if omit=="energy_only":
            steps=steps*steps.new_tensor([1.,0.])
        if omit=="direction_only":
            steps=steps*steps.new_tensor([0.,1.])
        return waveform(move(frame,steps))
