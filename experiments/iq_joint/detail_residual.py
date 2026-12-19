"""Learn a native-rate complex waveform correction beyond two frozen action sets."""
import torch
from torch import nn
from torch.nn import functional as F
import branch_calibration as parent
import packet_diversity as pdv
from coherent_consensus import phase_tie
from iq_inverse import delay
from sample_field import rms
from panel import DETAIL_RESIDUAL_ARMS as ARMS

SCALE=(.25,.5,1.,1.5)


def first(key):
    return ARMS[ARMS.index(key)//4*4]


def group(key):
    start=ARMS.index(first(key))
    return ARMS[start:start+4]


def config(key):
    g,j=divmod(ARMS.index(key),4)
    return dict(guide=bool(g%2),simulation=g>=2,strength=SCALE[j])


def render_pair(z,options,q):
    # Reconstruct the exact PDV4 and NRW25 objectives from a shared physical basis.
    atoms,w,ref=options
    new,risk,blend,old,stable=q.unbind(-1)
    fixed=torch.stack((old,blend,stable,old,stable),3)
    def render(index):
        coeff=w[torch.arange(len(z),device=z.device),index]
        return z+(coeff[:,:,None]*atoms).sum(1)
    return render(pdv.select(fixed,ref,"base_fixed")),render(pdv.select(q,ref,"constant_time"))


class Block(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.net=nn.Sequential(nn.GroupNorm(4,32),nn.Conv1d(32,32,5,padding=2*d,
                               dilation=d,groups=4),nn.SiLU(),nn.Conv1d(32,32,1))

    def forward(self,h):
        return h+self.net(h)


class Editor(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Conv1d(12,32,5,padding=2),*[Block(d) for d in (1,4,16,64)])
        self.mix=nn.Conv1d(32,12,1)
        self.noise=nn.Conv1d(32,1,1)
        nn.init.zeros_(self.mix.weight)
        nn.init.zeros_(self.mix.bias)

    def forward(self,y,a,b):
        scale=rms(a)
        u=a/scale
        raw=y/rms(y)
        shift=torch.zeros_like(scale)
        v,p=phase_tie(u,raw,shift)
        w,q=phase_tie(u,delay(raw,-24),1.-shift)
        innovation=torch.where(q>p,w,v)-u
        diff=(b-a)/scale
        left=F.pad(u[:,:-1],(1,0))
        right=F.pad(u[:,1:],(0,1))
        bank=torch.stack((u,innovation,4.*diff,.5*(right-left),
                          .25*(left+right-2*u),u*(u.abs().square()-1.).clamp(-1.,3.)),1)
        h=self.net(torch.cat((bank.real,bank.imag),1))
        real,imag=self.mix(h).chunk(2,1)
        residual=(torch.complex(real,imag)*bank).sum(1)
        # Smooth 2% relative RMS limit at unit strength. Initialization reproduces PDV4.
        delta=.01*scale*residual/(1.+.25*residual.abs().square().mean(1,True)).sqrt()
        return delta,h


def choose(key,a,delta,proxy):
    amount=config(key)["strength"]
    return a+amount*delta,torch.full_like(proxy,amount)


class Recovery(nn.Module):
    def __init__(self,key,n):
        super().__init__()
        first(key)
        self.key=key
        self.parent=parent.Recovery("BCL24",n)
        self.editor=Editor()

    @torch.no_grad()
    def proposals(self,y):
        a,b=render_pair(*self.parent.proposals(y))
        delta,_=self.editor(y,a,b)
        return a,delta,rms(delta)

    def forward(self,y):
        return choose(self.key,*self.proposals(y))[0]
