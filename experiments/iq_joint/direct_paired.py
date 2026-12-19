"""Independent PDV4 continuation with physically protected directions and disjoint calibration."""
import torch
from torch import nn
from torch.nn import functional as F
import packet_diversity as pdv
from complex_wave import Synthesizer,rms
from panel import DIRECT_PAIRED_ARMS as ARMS

N=5
BINS=12
RULES=("channel","local","sum","half","sum_positive","joint_positive","calibrated","supported")


def first(key):
    return ARMS[ARMS.index(key)//8*8]


def group(key):
    start=ARMS.index(first(key))
    return ARMS[start:start+8]


def config(key):
    i=ARMS.index(key)//8
    return dict(expanded=i>0,identity=i!=2,tangent=i in (3,5,6,7),balance=i>=4,
                pooled=i>=6,twins=i==7)


def project(a,d):
    """Ridge projection off packet-wide amplitude/phase, image, cubic and phase-ramp modes."""
    u=a/rms(a)
    t=torch.linspace(-1.,1.,a.shape[-1],device=a.device,dtype=a.real.dtype)
    span=torch.stack((u,u.conj(),u*(u.abs().square()-1.),u*t),1)
    span=span/(span.abs().square().sum(2,True)+1.e-6).sqrt()
    gram=span.conj()@span.transpose(1,2)
    rhs=span.conj()@d.transpose(1,2)
    coeff=torch.linalg.solve(gram+1.e-4*torch.eye(4,device=a.device,dtype=a.dtype),rhs)
    return d-coeff.transpose(1,2)@span


def summary_features(a,waves,context,level):
    # IQ and change statistics only; no prediction, reference, role or scene inputs.
    x=waves/rms(a)[:,None]
    z=a[:,None]/rms(a)[:,None]
    diff=x-z
    def pooled(v):
        return F.adaptive_avg_pool1d(v,8)
    def band(v):
        return pooled(torch.fft.fft(v,norm="ortho").abs().square().log1p())
    cross=diff*z.conj()
    prev=F.pad(x[:,:,:-1],(1,0))
    lag=x*prev.conj()/(x.abs()*prev.abs()+.02)
    local=torch.cat((pooled(cross.real),pooled(cross.imag),pooled(diff.abs()),
                     pooled((diff.abs()*100).log1p()),band(x),band(diff*20),
                     pooled(lag.real),pooled(lag.imag)),2)
    return torch.cat((context,level,local.flatten(1)),1)


class Selector(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("center",torch.zeros(352+16+N*64))
        self.register_buffer("scale",torch.ones_like(self.center))
        self.predict=nn.Sequential(nn.Linear(len(self.center),192),nn.LayerNorm(192),nn.SiLU(),
                                   nn.Linear(192,128),nn.SiLU(),nn.Linear(128,N*5))
        self.register_buffer("cuts",torch.zeros(N,BINS-1))
        self.register_buffer("utility",torch.zeros(N,BINS))
        self.register_buffer("lower",torch.zeros(N,BINS))

    def forward(self,x):
        z=((x-self.center)/self.scale).clamp(-6,6)
        return self.predict(z).view(len(x),N,5)

    def lookup(self,score):
        bins=(score[:,:,None]>self.cuts[None]).long().sum(2)
        arms=torch.arange(N,device=score.device)[None]
        return self.utility[arms,bins],self.lower[arms,bins]


def expected(logits):
    # q estimates the probability that the two endpoints differ in correctness.
    p=logits[:,:,:4].softmax(2)
    q=p[:,:,1]+p[:,:,2]
    return q*torch.tanh(.5*logits[:,:,4])


def choices(a,edits,y):
    common,local=edits.unbind(1)
    return torch.stack((a+common,a+local,a+common+local,a+.5*(common+local),y),1)


def select(key,values):
    i=ARMS.index(key)%8
    if i<4:
        return torch.full((len(values),),i+1,device=values.device,dtype=torch.long)
    if i==4:
        return (values[:,2,0]>0).long()*3
    v,index=values[:,:,i-5].max(1)
    return torch.where(v>0,index+1,0)


def choose(key,a,waves,values):
    idx=select(key,values)
    selected=waves[torch.arange(len(a),device=a.device),(idx-1).clamp_min(0)]
    return torch.where(idx[:,None]>0,selected,a),idx[:,None].float()


class Editor(nn.Module):
    def __init__(self):
        super().__init__()
        self.field=Synthesizer()
        self.field.guard=nn.Identity()
        self.selector=Selector()

    def edits(self,y,a,protected):
        d,context,slow,fast,level=self.field(y,a)
        if protected:
            d=project(a,d)
        return d,context,level

    def observe(self,y,a,protected):
        d,ctx,level=self.edits(y,a,protected)
        waves=choices(a,d,y)
        return waves,summary_features(a,waves,ctx,level)


class Recovery(nn.Module):
    def __init__(self,key,n,parent=None):
        super().__init__()
        self.key=key
        self.protect=config(key)["tangent"]
        self.parent=pdv.Recovery("PDV4",n) if parent is None else parent
        self.parent.eval().requires_grad_(False)
        self.editor=Editor()

    @torch.no_grad()
    def proposals(self,y):
        a=self.parent(y)
        waves,features=self.editor.observe(y,a,self.protect)
        selector=self.editor.selector
        score=expected(selector(features))
        return a,waves,torch.stack((score,*selector.lookup(score)),2)

    def forward(self,y):
        return choose(self.key,*self.proposals(y))[0]
