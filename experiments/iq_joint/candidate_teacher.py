"""Compare single-packet candidate assessors with and without training-only reference distillation."""
import copy
import math
import torch
from torch import nn
from torch.nn import functional as F
import native_pair as fixed
from complex_wave import analysis,WIDTH
from detail_residual import rms
from panel import CANDIDATE_TEACHER_ARMS as ARMS

RULES=("base","events","guided_base","guided_events","margin","other","consensus","protected")
N=3


def first(key):
    return ARMS[ARMS.index(key)//8*8]


def group(key):
    j=ARMS.index(first(key))
    return ARMS[j:j+8]


def generator(key):
    return fixed.ARMS[ARMS.index(first(key))]


def endpoint_inputs(x,window):
    # The four endpoints are kept distinct. No data from another packet enters a comparison.
    u=x.flatten(0,1)
    u=u/rms(u)
    def correlation(lag):
        p=F.pad(u[:,:-lag],(lag,0))
        return u*p.conj()/(u.abs()*p.abs()+.015)
    one,two,long=correlation(1),correlation(2),correlation(24)
    time=torch.stack((u.real,u.imag,u.abs(),(u.abs().square()-1.).clamp(-1.,5.),
                      one.real,one.imag,two.real,two.imag,long.real,long.imag),1)
    spec=analysis(u,window)
    power=spec.abs().square()
    p=power.mean(1)
    def average(z):
        return z.mean(1)
    local=(spec[:,1:]*spec[:,:-1].conj()).mean(1)/(p+.01)
    phase=(spec*torch.roll(spec,1,2).conj())/(power.sqrt()*torch.roll(power.sqrt(),1,2)+.01)
    freq=torch.stack((p.log1p(),power.log1p().mean(1),average(power.square()).log1p(),
                      local.real,local.imag,average(phase.real),average(phase.imag),
                      average(spec.abs())),1)
    return time,freq


def conv(c,d,k,s):
    return nn.Sequential(nn.Conv1d(c,d,k,stride=s,padding=k//2),nn.GroupNorm(8,d),nn.SiLU())


class Assessor(nn.Module):
    def __init__(self):
        super().__init__()
        self.time=nn.Sequential(conv(10,40,9,4),conv(40,48,7,2),conv(48,64,5,2),
                                conv(64,64,5,1),nn.AdaptiveAvgPool1d(16))
        self.freq=nn.Sequential(conv(8,32,5,1),conv(32,48,5,2),conv(48,48,3,2))
        self.embed=nn.Sequential(nn.Linear(64*16+48*16,320),nn.LayerNorm(320),nn.SiLU(),nn.Linear(320,192))
        self.layers=nn.Linear(192,4*160)
        self.margin=nn.Linear(192,1)
        self.clean=nn.Linear(192,1)
        self.pair=nn.Sequential(nn.Linear(192*5,256),nn.SiLU(),nn.Linear(256,128),
                                nn.SiLU(),nn.Linear(128,3+4+3+3))

    def forward(self,inputs):
        time,freq=inputs
        z=self.embed(torch.cat((self.time(time).flatten(1),self.freq(freq).flatten(1)),1)).reshape(-1,4,192)
        a=z[:,:1].expand(-1,3,-1)
        c=z[:,1:]
        d=c-a
        context=z.mean(1,True).expand_as(c)
        values=self.pair(torch.cat((a,c,d,d.abs(),context),2))
        # No classifier or class-index output. All signals are relative to a or
        # normalized features of the waveform being assessed.
        gain,events,other,cross=values.split((3,4,3,3),2)
        return dict(gain=gain,events=events,other=other,cross=cross,
                    clean=self.clean(z[:,1])[:,0],margin=self.margin(z)[:,:,0],
                    features=F.normalize(self.layers(z).view(len(z),4,4,160),dim=-1))


def sign(logits):
    _,p,q=logits.softmax(-1).unbind(-1)
    return p-q


def improvement(events):
    # States: neither matches, candidate only, anchor only, both match.
    p=events.softmax(-1)
    return p[:,:,1]-p[:,:,2]


def decision_values(control,student):
    base,hard=sign(control["gain"]),improvement(control["events"])
    direct,outcome=sign(student["gain"]),improvement(student["events"])
    gap=student["margin"][:,1:]-student["margin"][:,:1]
    other,cross=sign(student["other"]),sign(student["cross"])
    # Equal-weight estimate, followed by an independent abstention rule.
    mix=(direct+outcome+other+cross)*.25
    safe=(direct>0)&(outcome>0)&(other>0)&(cross>0)&(student["clean"][:,None]<0)
    protected=torch.where(safe,mix,torch.zeros_like(mix))
    return torch.stack((base,hard,direct,outcome,gap,other,mix,protected),2)


def select(key,values):
    mode=ARMS.index(key)%8
    value,index=values[:,:,mode].max(1)
    return torch.where(value>0,index+1,0)


def choose(key,a,waves,values):
    idx=select(key,values)
    v=waves[torch.arange(len(a),device=a.device),(idx-1).clamp_min(0)]
    return torch.where(idx[:,None]>0,v,a),idx[:,None].float()


class Recovery(nn.Module):
    def __init__(self,key,n,parent=None):
        super().__init__()
        self.key=key
        self.parent=fixed.Recovery(generator(key),n) if parent is None else parent
        self.parent.editor.risk=nn.Identity()
        self.parent.eval().requires_grad_(False)
        self.register_buffer("window",torch.sin((torch.arange(WIDTH)+.5)*(math.pi/WIDTH)))
        prototype=Assessor()
        self.editor=nn.ModuleList((prototype,copy.deepcopy(prototype)))

    def encode(self,a,waves):
        return endpoint_inputs(torch.cat((a[:,None],waves),1),self.window)

    @torch.no_grad()
    def proposals(self,y):
        a=self.parent.parent(y)
        waves=self.parent.editor.synthesis(y,a)[0]
        inputs=self.encode(a,waves)
        return a,waves,decision_values(*(f(inputs) for f in self.editor))

    @torch.no_grad()
    def forward(self,y):
        a=self.parent.parent(y)
        waves=self.parent.editor.synthesis(y,a)[0]
        model=self.editor[int(ARMS.index(self.key)%8>=2)]
        outputs=model(self.encode(a,waves))
        return choose(self.key,a,waves,decision_values(outputs,outputs))[0]
