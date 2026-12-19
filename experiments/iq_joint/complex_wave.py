"""Single-packet, phase-equivariant recovery by complex spectral and time-domain corrections."""
import math
import torch
from torch import nn
from torch.nn import functional as F
import packet_diversity as pdv
from iq_inverse import delay
from coherent_consensus import phase_tie
from detail_residual import Block,rms
from panel import COMPLEX_WAVE_ARMS as ARMS

RULES=("spectral","local","sum","protected")
N=4
WIDTH=64
HOP=WIDTH//2


def first(key):
    return ARMS[ARMS.index(key)//4*4]


def group(key):
    start=ARMS.index(first(key))
    return ARMS[start:start+4]


def config(key):
    g,j=divmod(ARMS.index(key),4)
    return dict(identity=g>0,distill=g in (2,4,5),simulation=g>=3,
                preserve=g==5,rule=RULES[j])


def analysis(z,window):
    frames=F.pad(z,(HOP,HOP)).unfold(1,WIDTH,HOP)
    return torch.fft.fft(frames*window,norm="ortho")


def synthesize(coefficients,window):
    frames=torch.fft.ifft(coefficients,norm="ortho")*window
    return (frames[:,:-1,HOP:]+frames[:,1:,:HOP]).flatten(1)


def orthogonal(z,u):
    return z-u*((z*u.conj()).sum(1,True)/u.abs().square().sum(1,True).clamp_min(1.e-7))


def native_inputs(y,a):
    u=a/rms(a)
    raw=y/rms(y)
    zero=torch.zeros_like(u.real[:,:1])
    p,cp=phase_tie(u,raw,zero)
    q,cq=phase_tie(u,delay(raw,-24),1.-zero)
    v=torch.where(cq>cp,q,p)
    d=v-u
    prev=lambda z:F.pad(z[:,:-1],(1,0))
    nxt=lambda z:F.pad(z[:,1:],(0,1))
    def phase(x,z):
        return x*z.conj()/(x.abs()*z.abs()+.02)
    def smooth(z,width):
        return F.avg_pool1d(z[:,None],width,1,width//2)[:,0]
    p1=phase(u,prev(u))
    p2=phase(v,prev(v))
    cross=phase(v,u)
    contrast=d*u.conj()
    energy=d.abs().square()
    envelope=(u.abs().square()-1.).clamp(-1.,4.)
    signals=torch.stack((u.abs(),v.abs(),d.abs(),smooth(energy,9),smooth(energy,65),
                         envelope,smooth(envelope,9),smooth(envelope,65),
                         p1.real,p1.imag,p2.real,p2.imag,cross.real,cross.imag,
                         contrast.real,contrast.imag),1).clamp(-8.,8.)
    basis=torch.stack((u,d,.5*(nxt(u)-prev(u)),.25*(nxt(u)+prev(u)-2.*u),
                       .5*(nxt(d)-prev(d)),u*envelope),1)
    return u,d,signals,basis


def spectral_inputs(x,d):
    def power(v):
        return v.abs().square().mean(1)
    xx=power(x)
    dd=power(d)
    xy=(d*x.conj()).mean(1)/((xx*dd).sqrt()+1.e-4)
    corr=(x[:,1:]*x[:,:-1].conj()).mean(1)/(xx+.01)
    return torch.stack((xx.log1p(),dd.log1p(),xy.real,xy.imag,corr.real,corr.imag,
                        dd/(xx+dd+.001),power(x+d).log1p()),1)


def complex_conv(a):
    real,imag=a.chunk(2,1)
    return torch.complex(real,imag)


def spectral_conv(inputs,outputs):
    return nn.Conv1d(inputs,outputs,5,padding=2,padding_mode="circular")


class Synthesizer(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("window",torch.sin((torch.arange(WIDTH)+.5)*(math.pi/WIDTH)))
        self.spectral=nn.Sequential(spectral_conv(8,32),nn.SiLU(),spectral_conv(32,32),nn.SiLU())
        self.temporal=nn.Sequential(nn.Conv1d(16,32,5,padding=2),Block(1),Block(4),Block(16),Block(64))
        self.stationary=nn.Sequential(nn.Linear(32*WIDTH,192),nn.SiLU(),nn.Linear(192,160))
        self.innovation=nn.Sequential(nn.Linear(32*16,192),nn.SiLU(),nn.Linear(192,160))
        self.response=nn.Linear(160,32)
        self.condition=nn.Linear(320,32)
        self.taps=nn.Conv1d(32,4,1)
        self.mixer=nn.Sequential(nn.Conv1d(32,16,1),nn.SiLU(),nn.Conv1d(16,12,1))
        self.level=nn.Conv1d(32,1,1)
        self.guard=nn.Sequential(nn.Linear(320+32,96),nn.SiLU(),nn.Linear(96,3))
        for h in (self.taps,self.mixer[-1]):
            nn.init.zeros_(h.weight)
            nn.init.zeros_(h.bias)

    def forward(self,y,a):
        u,d,signals,basis=native_inputs(y,a)
        x=analysis(u,self.window)
        observed=analysis(d,self.window)
        spectral=self.spectral(spectral_inputs(x,observed))
        h=self.temporal(signals)
        pooled=F.adaptive_avg_pool1d(h,16)
        stable=self.stationary(spectral.flatten(1))
        instant=self.innovation(pooled.flatten(1))
        code=torch.cat((stable,instant),1)
        # One complex frequency response shared across time; sample coefficients vary locally.
        taps=complex_conv(self.taps(spectral+self.response(stable)[:,:,None]))
        filtered=x*taps[:,0,None]+observed*taps[:,1,None]
        common=orthogonal(synthesize(filtered,self.window),u)
        hidden=h+self.condition(code)[:,:,None]
        local=orthogonal((complex_conv(self.mixer(hidden))*basis).sum(1),u)
        # Output is continuous, with no fixed radius or finite waveform dictionary.
        changes=.02*rms(a)[:,None]*torch.stack((common,local),1)
        guard_input=torch.cat((code,h.mean(2)),1).detach()
        return changes,self.guard(guard_input),stable,instant,self.level(pooled)[:,0]


def fraction(logits):
    _,benefit,harm=logits.softmax(1).unbind(1)
    return ((benefit-harm)/(benefit+harm+.005)).clamp(0.,1.)


def proposals(a,edits,logits):
    amount=fraction(logits)
    total=edits.sum(1)
    return a,torch.cat((edits,total[:,None],(amount[:,None]*total)[:,None]),1),amount


def select(key,amount):
    i=ARMS.index(key)%4+1
    code=torch.full_like(amount,i,dtype=torch.long)
    return torch.where(amount>0,code,0) if i==4 else code


def choose(key,a,edits,amount):
    idx=select(key,amount)
    delta=edits[torch.arange(len(a),device=a.device),(idx-1).clamp_min(0)]
    return torch.where(idx[:,None]>0,a+delta,a),idx[:,None].float()


class Recovery(nn.Module):
    def __init__(self,key,n):
        super().__init__()
        first(key)
        self.key=key
        self.parent=pdv.Recovery("PDV4",n)
        self.editor=Synthesizer()

    @torch.no_grad()
    def proposals(self,y):
        a=self.parent(y)
        return proposals(a,*self.editor(y,a)[:2])

    def forward(self,y):
        return choose(self.key,*self.proposals(y))[0]
