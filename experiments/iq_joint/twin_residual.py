"""A paired-noise inverse with separate per-realization and channel latents."""
import torch
from torch import nn
from torch.nn import functional as F

from action_surface import chart,move
from band_space import spectral,waveform,norm
from iq_inverse import power
from panel import TWIN_RESIDUAL_ARMS as ARMS
from temporal_critic import CriticInverse

WIDTH=128
PATCH=16
TWINS=12


def design(key):
    if key not in ARMS:
        raise ValueError("Unknown paired inverse")
    i=ARMS.index(key)
    return bool(i&4),bool(i&2),bool(i&1)


def observe(parent,y):
    first,last,frame,features=chart(parent.prior,y)
    steps=parent.value.decide(parent.value(features))
    base=waveform(move(frame,steps))
    return torch.stack((y,first,last,base),1),steps


def tokens(w):
    q=w.reshape(w.size(0),w.size(1),-1,PATCH).transpose(1,2)
    return torch.view_as_real(q).flatten(2)


def signal(p):
    v=p.reshape(p.size(0),-1,2)
    return torch.complex(v[...,0],v[...,1])


class Context(nn.Module):
    """Mix neighboring patches and repeated positions across 256-sample windows."""
    def __init__(self,dilation):
        super().__init__()
        self.norm=nn.LayerNorm(WIDTH)
        self.local=nn.Conv1d(WIDTH,WIDTH,5,dilation=dilation,padding=2*dilation,groups=WIDTH)
        self.gate=nn.Linear(WIDTH*3,WIDTH*2)
        self.out=nn.Linear(WIDTH,WIDTH)

    def forward(self,x):
        h=self.norm(x)
        local=self.local(h.transpose(1,2)).transpose(1,2)
        q=h.reshape(h.size(0),-1,16,WIDTH)
        repeated=q.mean(1,True).expand_as(q).reshape_as(h)
        z=self.gate(torch.cat((h,local,repeated),-1))
        return x+self.out(F.glu(z,dim=-1))


class TwinEditor(nn.Module):
    def __init__(self,key):
        super().__init__()
        self.free,self.physical,self.protect=design(key)
        self.stem=nn.Sequential(nn.Linear(8*PATCH,WIDTH),*[Context(d) for d in (1,2,4,8)],nn.LayerNorm(WIDTH))
        self.noise=nn.Linear(WIDTH,2*PATCH)
        self.channel=nn.Linear(WIDTH,2*PATCH)
        self.fuse=nn.Sequential(nn.Linear(WIDTH+4*PATCH,WIDTH),nn.SiLU(),Context(1),nn.LayerNorm(WIDTH))
        self.global_edit=nn.Linear(WIDTH,2)
        if self.free:
            self.detail=nn.Linear(WIDTH,2*PATCH)
            nn.init.zeros_(self.detail.weight)
            nn.init.zeros_(self.detail.bias)
        nn.init.zeros_(self.global_edit.weight)
        nn.init.zeros_(self.global_edit.bias)

    def forward(self,waves,steps):
        y,a,z,base=waves.unbind(1)
        scale=power(base).mean(1,True).clamp_min(1.e-8).sqrt()
        received=power(y).mean(1,True).clamp_min(1.e-8).sqrt()
        obs=torch.stack((y/received,base/scale,(a-base)/scale,(z-base)/scale),1)
        h=self.stem(tokens(obs))
        n=self.noise(h)
        c=self.channel(h)
        joint=self.fuse(torch.cat((h,n,c),-1))
        adjustment=.5*self.global_edit(joint.mean(1,True)).tanh()
        left,right=spectral(a),spectral(z)
        na,nb=norm(left),norm(right)
        frame=(left/na,right/nb,na,nb)
        out=waveform(move(frame,(steps+adjustment).clamp(0.,1.)))
        if self.free:
            out=out+.16*scale*signal(self.detail(joint).tanh())
        return out,received*signal(n),received*signal(c)


class TwinInverse(nn.Module):
    def __init__(self,key,n,parent=None):
        super().__init__()
        self.parent=CriticInverse("TC1",n) if parent is None else parent
        self.parent.eval().requires_grad_(False)
        self.editor=TwinEditor(key)

    def source_omissions(self):
        return ["raw","full","reference","anchor"]

    def forward(self,y,*,omit=""):
        waves,steps=observe(self.parent,y)
        if omit=="reference":
            return waves[:,1]
        if omit=="anchor":
            return waves[:,3]
        return self.editor(waves,steps)[0]


def component_loss(n,c,y,s,target,twins):
    noise=y-s
    channel=s-target
    scale=power(y).mean(1).clamp_min(1.e-6)
    def rel(err,ref):
        return power(err).mean(1)/(power(ref).mean(1)+.01*scale)
    separated=(rel(n-noise,noise)+rel(c-channel,channel)).mean()
    # Each of the first 12 observations is paired with its independent redraw.
    a=slice(0,twins)
    b=slice(twins,2*twins)
    dn=(n[a]-n[b])-(y[a]-y[b])
    same=c[a]-c[b]
    pair=((power(dn).mean(1)+power(same).mean(1))/
          (power(y[a]-y[b]).mean(1)+.01*scale[a])).mean()
    return separated+.5*pair


def losses(editor,waves,steps,clean,s,teacher,baseline,read,twins):
    y,_,_,base=waves.unbind(1)
    z,n,c=editor(waves,steps)
    logits=read(z)
    p=teacher.softmax(1)
    conf,label=p.max(1,True)
    logp=logits.log_softmax(1)
    kl=F.kl_div(logp,p,reduction="none").sum(1,True)
    kd=(conf*kl).mean()
    phys=power(z-clean).mean(1)
    ref=power(base-clean).mean(1)
    scale=power(base).mean(1).clamp_min(1.e-6)
    reconstruction=((phys-ref)/(ref+.004*scale)).mean()
    detail=(power(z-base).mean(1)/scale).mean()
    protection=z.real.new_zeros(())
    if editor.protect:
        # Use the correct class of the clean teacher, never transmitter truth.
        good=baseline.argmax(-1)==label
        best=baseline.softmax(-1).gather(2,label[:,:,None].expand(-1,2,1)).squeeze(2).amax(1,True)
        miss=(best-logp.exp().gather(1,label)).relu()
        protection=(conf*miss*(1.+2.*good.any(1,True).float())).mean()
    extra=z.real.new_zeros(())
    if editor.physical:
        extra=component_loss(n,c,y,s,clean,twins)
    total=reconstruction+.5*detail+.15*kd+.3*protection+.05*extra
    return total,torch.stack((reconstruction,detail,kd,protection,extra)).detach()
