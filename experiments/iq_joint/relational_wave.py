"""A single-IQ correction conditioned on a packet-specific latent vector."""
import torch
from torch import nn
from torch.nn import functional as F

from coherent_consensus import phase_tie
from cross_equalizer import advance, distance, grouped, rms
from cycle_field import CycleBlock, WIDTH, PERIOD
from iq_inverse import delay
from panel import RELATIONAL_WAVE_ARMS as KEYS

PARENT = "PGT2"
CONFIG = dict(zip(KEYS,((False,False),(True,False),(False,True),(True,True)),strict=True))
FIELDS = ("loss","wave","guidance","feature","hold","reference_error","change",
          "between","within","latent_spread","grad")


def group_keys(i):
    if i not in range(len(KEYS)):
        raise ValueError("Unknown relational fit")
    return KEYS[i:i+1]


def inputs(y,anchor,period):
    u,v = anchor/rms(anchor),y/rms(y)
    zeros = u.real[:,:1]*0
    raw,r = phase_tie(u,v,zeros)
    shifted,s = phase_tie(u,delay(v,-24),1.+zeros)
    observed = torch.where(s>r,shifted,raw)
    residual = observed-u
    a,b = delay(u,period),delay(u,-period)
    unit = u/(u.abs()+.04)
    paths = torch.stack((u,observed,residual,delay(u,1),delay(u,-1),delay(observed,1),
                         delay(observed,-1),a,b,u*u.abs().square().clamp_max(4.)),1)
    data = torch.view_as_real(paths*unit[:,None].conj()).movedim(-1,2)
    x = data.reshape(len(y),20,-1,4).transpose(2,3).reshape(len(y),80,-1)
    return x,unit,residual,.5*(a+b)-u


class Recovery(nn.Module):
    def __init__(self,key,n,backbone):
        super().__init__()
        self.key,self.n,self.period = key,n,PERIOD[n]
        self.relations,self.twins = CONFIG[key]
        self.backbone = backbone.eval().requires_grad_(False)
        self.stem = nn.Conv1d(80,WIDTH,1)
        self.layers = nn.ModuleList(CycleBlock(i) for i in (1,4,8,1))
        self.norm = nn.GroupNorm(8,WIDTH)
        self.packet = nn.Sequential(nn.Linear(16*WIDTH,192),nn.SiLU(),nn.Linear(192,WIDTH))
        self.condition = nn.Linear(WIDTH,2*WIDTH)
        self.output = nn.Sequential(nn.Conv1d(WIDTH,WIDTH,1),nn.SiLU(),nn.Conv1d(WIDTH,16,1))
        nn.init.zeros_(self.output[-1].weight)
        nn.init.zeros_(self.output[-1].bias)

    def edit(self,y,anchor):
        features,unit,detail,cycle = inputs(y,anchor,self.period)
        h = self.stem(features)
        for layer in self.layers:
            h = layer(h,self.period//4)
        h = self.norm(h)
        regions = h.reshape(len(y),WIDTH,8,-1)
        std,mu = torch.std_mean(regions,dim=-1,unbiased=False)
        latent = F.normalize(self.packet(torch.cat((mu,std),2).flatten(1)),dim=1)
        a,b = self.condition(latent*WIDTH**.5).chunk(2,1)
        z = h*(1.+.5*a.tanh()[:,:,None])+.5*b[:,:,None]
        raw = self.output(z).reshape(len(y),4,4,-1).transpose(2,3).reshape(len(y),4,-1)
        re,im,mix,repeat = raw.unbind(1)
        step = .035*torch.complex(re,im)*unit+.18*mix.tanh()*detail+.05*repeat.tanh()*cycle
        # The norm limit applies independently to each proposed waveform.
        bounded = step/(1.+step.abs().square().mean(1,True)/.1**2).sqrt()
        return anchor+rms(anchor)*bounded,latent

    def forward(self,y):
        return self.edit(y,self.backbone(y))[0]


def relations(z,logits,features):
    # The first 24 rows and the next 24 are the same physical packets in
    # different conditions. Neither their diagonals nor clean controls are
    # used in the inter-packet statistic. Only training sees this grouping.
    a,b = z[:48].chunk(2)
    p = F.normalize(logits[:24].softmax(1),dim=1)
    f = F.normalize(features[:24].flatten(1),dim=1)
    target = .5*(p@p.T+f@f.T)
    mask = ~torch.eye(24,device=z.device,dtype=torch.bool)
    between = sum(((u@v.T-target).square()*mask).sum() for u,v in ((a,a),(b,b),(a,b)))/(3*24*23)
    within = .5*(a-b).square().sum(1).mean()
    spread = 1.-z[:48].mean(0).square().sum()
    return between,within,spread


def objective(net,y,signal,x,kind,reader):
    with torch.no_grad():
        old = net.backbone(y)
        teacher,h0 = reader(x[:24])
        weight = teacher.softmax(1).amax(1).repeat(2)
        anchor = torch.where((kind==2)[:,None],advance(signal),signal)
        reference = distance(old[:48],x[:48],anchor[:48]).mean()
    out,z = net.edit(y,old)
    wave = distance(out[:48],x[:48],anchor[:48]).mean()
    logits,h = reader(out[:48])
    soft = F.kl_div((logits/2).log_softmax(1),(teacher/2).softmax(1).repeat(2,1),reduction="none").sum(1)*4
    cosine = 1.-F.cosine_similarity(h.flatten(1),h0.flatten(1).repeat(2,1),dim=1)
    guide,feature = (weight*soft).mean(),(weight*cosine).mean()
    amount = (rms(out-old)/rms(y)).flatten()
    hold = (amount.square()*(1.+15.*(kind==0).float())).mean()
    between,within,spread = relations(z,teacher,h0)
    loss = wave+.05*(guide+.6*feature)+2.*hold
    if net.relations:
        loss = loss+.12*between
    if net.twins:
        loss = loss+.02*within
    return loss,torch.stack((loss,wave,guide,feature,hold,reference,amount[:48].mean(),
                             between,within,spread)).detach()
