"""Independent synthesis in received and restored sample coordinates. Single-IQ routing."""
import math
import torch
from torch import nn
from torch.nn import functional as F
import packet_diversity as pdv
from complex_wave import (analysis,synthesize,spectral_inputs,spectral_conv,
                          complex_conv,orthogonal,WIDTH)
from detail_residual import Block,rms
from coherent_consensus import phase_tie
from iq_inverse import delay
from panel import NATIVE_PAIR_ARMS as ARMS

RULES=("native","detail","literal_only","generated","all","local_generated","local_all","protected")
N=3


def first(key):
    return ARMS[ARMS.index(key)//8*8]


def group(key):
    i=ARMS.index(first(key))
    return ARMS[i:i+8]


def config(key):
    g,v=divmod(ARMS.index(key),8)
    return dict(identity=g>=1,direction=g>=2,complement=g>=3,
                paired_noise=g>=4,layers=g>=5,rule=RULES[v])


def aligned_difference(u,v,lag):
    # Each waveform remains in its own coordinate system. Only a comparison
    # input may be shifted. The candidate corresponding to y is always literal.
    zero=torch.zeros_like(u[:,:1].real)
    direct,cd=phase_tie(u,v,zero)
    moved,cm=phase_tie(u,delay(v,lag),1.-zero)
    return torch.where(cm>cd,moved,direct)-u


def features(u,d):
    prev=lambda z:F.pad(z[:,:-1],(1,0))
    nxt=lambda z:F.pad(z[:,1:],(0,1))
    def cross(a,b):
        return a*b.conj()/(a.abs()*b.abs()+.02)
    v=u+d
    up=cross(u,prev(u))
    vp=cross(v,prev(v))
    joint=cross(v,u)
    corr=d*u.conj()
    en=u.abs().square()
    err=d.abs().square()
    def smooth(x,n):
        return F.avg_pool1d(x[:,None],n,1,n//2)[:,0]
    signals=torch.stack((u.abs(),v.abs(),d.abs(),smooth(err,9),smooth(err,65),
                         (en-1.).clamp(-1.,4.),smooth(en,9),smooth(en,65),
                         up.real,up.imag,vp.real,vp.imag,joint.real,joint.imag,
                         corr.real,corr.imag),1).clamp(-8.,8.)
    basis=torch.stack((u,d,.5*(nxt(u)-prev(u)),.25*(nxt(u)+prev(u)-2.*u),
                       .5*(nxt(d)-prev(d)),u*(en-1.).clamp(-1.,4.)),1)
    return signals,basis


class Channel(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("window",torch.sin((torch.arange(WIDTH)+.5)*(math.pi/WIDTH)))
        self.time=nn.Sequential(nn.Conv1d(16,32,5,padding=2),*[Block(i) for i in (1,4,16,64)])
        self.freq=nn.Sequential(spectral_conv(8,32),nn.SiLU(),spectral_conv(32,32),nn.SiLU())
        self.context=nn.Sequential(nn.Linear(32*(16+WIDTH),192),nn.SiLU(),nn.Linear(192,128))
        self.condition=nn.Linear(128,64)
        self.tap=nn.Conv1d(32,4,1)
        self.mix=nn.Sequential(nn.Conv1d(32,32,1),nn.SiLU(),nn.Conv1d(32,12,1))
        self.level=nn.Conv1d(32,1,1)
        for layer in (self.tap,self.mix[-1]):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self,wave,u,d):
        signals,basis=features(u,d)
        h=self.time(signals)
        pooled=F.adaptive_avg_pool1d(h,16)
        x,y=analysis(u,self.window),analysis(d,self.window)
        f=self.freq(spectral_inputs(x,y))
        code=self.context(torch.cat((f.flatten(1),pooled.flatten(1)),1))
        t,s=self.condition(code).chunk(2,1)
        coeff=complex_conv(self.tap(f+s[:,:,None]))
        spectrum=synthesize(x*coeff[:,0,None]+y*coeff[:,1,None],self.window)
        local=(complex_conv(self.mix(h+t[:,:,None]))*basis).sum(1)
        correction=.06*rms(wave)*orthogonal(spectrum+local,u)
        return wave+correction,code,self.level(pooled)[:,0]


class Evidence(nn.Module):
    """Learn evidence for each action from current IQ, not from PAMF at inference."""
    def __init__(self):
        super().__init__()
        self.simple=nn.Sequential(nn.Linear(256+3*6*16,256),nn.SiLU(),nn.Linear(256,9))
        self.time=nn.Sequential(nn.Conv1d(16,32,7,stride=2,padding=3),Block(1),Block(4),Block(16))
        self.freq=nn.Sequential(spectral_conv(8,32),nn.SiLU(),spectral_conv(32,32),nn.SiLU())
        self.compress=nn.Sequential(nn.Linear(32*(16+WIDTH),192),nn.SiLU(),nn.Linear(192,96))
        self.head=nn.Sequential(nn.Linear(256+3*96,192),nn.SiLU(),nn.Linear(192,3*11))

    def forward(self,waves,a,code,window):
        # Include the full, unshifted endpoint in the evidence network.
        u=(a/rms(a))[:,None].expand_as(waves).flatten(0,1)
        z=waves.flatten(0,1)
        d=z/rms(z)-u
        signals,_=features(u,d)
        simple=F.adaptive_avg_pool1d(signals[:,[0,1,2,4,14,15]],16).reshape(len(a),-1)
        base=self.simple(torch.cat((code,simple),1)).view(len(a),3,3)
        local=F.adaptive_avg_pool1d(self.time(signals),16)
        spectrum=self.freq(spectral_inputs(analysis(u,window),analysis(d,window)))
        latent=self.compress(torch.cat((local.flatten(1),spectrum.flatten(1)),1))
        head=self.head(torch.cat((code,latent.reshape(len(a),-1)),1)).view(len(a),3,11)
        return base,head


class Editor(nn.Module):
    def __init__(self):
        super().__init__()
        self.received=Channel()
        self.restored=Channel()
        self.risk=Evidence()

    def synthesis(self,y,a):
        raw=y/rms(y)
        anchor=a/rms(a)
        native,n1,p1=self.received(y,raw,aligned_difference(raw,anchor,24))
        detail,n2,p2=self.restored(a,anchor,aligned_difference(anchor,raw,-24))
        waves=torch.stack((y,native,detail),1)
        return waves,torch.cat((n1,n2),1),p1,p2

    def forward(self,y,a):
        waves,code,p1,p2=self.synthesis(y,a)
        scores,aux=self.risk(waves.detach(),a.detach(),code.detach(),self.received.window)
        return waves,scores,aux,p1,p2


def utility(scores,aux):
    def benefit(logits):
        _,good,bad=logits.softmax(-1).unbind(-1)
        return good-bad
    simple=benefit(scores)
    dense=benefit(aux[:,:,:3])
    hard=benefit(aux[:,:,3:6])
    return torch.stack((simple,dense,hard),2)


def select(key,values):
    mode=ARMS.index(key)%8
    if mode<2:
        return torch.full((len(values),),2+mode,device=values.device,dtype=torch.long)
    simple,rich,hard=values.unbind(-1)
    if mode==2:
        return (simple[:,0]>0).long()
    gain=simple if mode in (3,4) else rich
    if mode==7:
        gain=gain.masked_fill(hard<=0,-torch.inf)
    start=1 if mode in (3,5) else 0
    value,index=gain[:,start:].max(1)
    return torch.where(value>0,index+1+start,0)


def choose(key,a,waves,values):
    idx=select(key,values)
    pos=torch.arange(len(a),device=a.device)
    out=waves[pos,(idx-1).clamp_min(0)]
    return torch.where(idx[:,None]>0,out,a),idx[:,None].float()


class Recovery(nn.Module):
    def __init__(self,key,n):
        super().__init__()
        first(key)
        self.key=key
        self.parent=pdv.Recovery("PDV4",n)
        self.editor=Editor()

    @torch.no_grad()
    def proposals(self,y):
        a=self.parent(y)
        waves,scores,aux,*_=self.editor(y,a)
        return a,waves,utility(scores,aux)

    def forward(self,y):
        return choose(self.key,*self.proposals(y))[0]
