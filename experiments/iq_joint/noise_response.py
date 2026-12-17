"""Single-packet transfer from receiver noise to the clean-reception recovery response."""
import torch
from torch import nn
from torch.nn import functional as F
from iq_inverse import power
from noise_reentry import Recovery as Parent,map_noise,consistency
from panel import RESPONSE_ARMS as ARMS
from sample_field import rms

PATCH=32
WIDTH=128
RULES=("second","direct","quarter","local")


def first(key):
    if key not in ARMS:
        raise ValueError("Invalid noise response model")
    return ARMS[ARMS.index(key)&~3]


def group(key):
    i=ARMS.index(first(key))
    return ARMS[i:i+4]


def design(key):
    i=ARMS.index(first(key))//4
    return bool(i&1),bool(i&2),RULES[ARMS.index(key)%4]


def basis(y,z,one,two):
    a,b=rms(y),rms(z)
    return torch.stack((y/a,z/b,one/a,two/a,map_noise(y,z,one)/b,map_noise(y,z,two)/b),1)


class Context(nn.Module):
    def __init__(self,lag):
        super().__init__()
        self.lag=lag
        self.layers=nn.Sequential(nn.Linear(WIDTH*4,WIDTH),nn.SiLU(),nn.Linear(WIDTH,WIDTH))

    def forward(self,x):
        y=F.layer_norm(x,(WIDTH,))
        k=self.lag
        a,b=F.pad(y[:,:-k],(0,0,k,0)),F.pad(y[:,k:],(0,0,0,k))
        return x+self.layers(torch.cat((y,a,b,y.mean(1,True).expand_as(y)),2))


class Filter(nn.Module):
    """Local complex mixtures for two distinct output coordinates."""
    def __init__(self):
        super().__init__()
        self.encoder=nn.Sequential(nn.Linear(PATCH*12,WIDTH),Context(1),Context(2),
                                   Context(4),nn.LayerNorm(WIDTH))

    def forward(self,x):
        u=x.reshape(len(x),6,-1,PATCH).transpose(1,2)
        return self.encoder(torch.view_as_real(u).flatten(2))


class Transfer(nn.Module):
    def __init__(self):
        super().__init__()
        self.time=Filter()
        self.freq=Filter()
        self.out=nn.ModuleList([nn.Sequential(nn.Linear(2*WIDTH,WIDTH),nn.SiLU(),
                               nn.Linear(WIDTH,12*PATCH)) for _ in range(2)])
        for net in self.out:
            nn.init.zeros_(net[-1].weight)
            nn.init.zeros_(net[-1].bias)

    def apply_field(self,i,a,b,waves):
        # Only an aggregate of the other coordinate is shared. Matching time
        # patch i to frequency band i would introduce a fictitious correspondence.
        features=torch.cat((a,b.mean(1,True).expand_as(a)),2)
        c=self.out[i](features).reshape(len(a),-1,6,PATCH,2).transpose(1,2)
        c=torch.view_as_complex(c.contiguous()).flatten(2)
        y,z,n,m,u,v=waves.unbind(1)
        a0,a1,a2,a3,a4,a5=c.unbind(1)
        noise=a0*n+a1*m+.1*a2*(y-n)
        correction=-a3*u-a4*v+.1*a5*z
        return torch.stack((noise,correction),1)

    def forward(self,x):
        freq=torch.fft.fft(x,norm="ortho")
        time_code=self.time(x)
        freq_code=self.freq(freq)
        temporal=self.apply_field(0,time_code,freq_code,x)
        spectral=self.apply_field(1,freq_code,time_code,freq)
        n,d=(temporal+torch.fft.ifft(spectral,norm="ortho")).unbind(1)
        return x[:,2]+n,d


def energy(x):
    return power(x).mean(1)


def structure(error,signal,variance):
    # Penalize error coherent with the actual signal, and correlated residuals.
    e=error.reshape(len(signal),-1,32)
    s=signal.reshape_as(e)
    projection=power((e*s.conj()).mean(2))/(power(s).mean(2)+.001)
    cost=projection.mean(1)/variance
    for lag in (1,4,16):
        a=error[:,lag:]
        b=error[:,:-lag]
        cost=cost+power((a*b.conj()).mean(1))/(3*variance.square())
    return cost


def objective(pred,noise,step,inputs,structured):
    n,d=pred
    ne=n-noise
    de=d-step
    nv=energy(noise)+.01
    dv=energy(step)+.002
    basic=energy(ne)/nv+energy(de)/dv
    if structured:
        basic=basic+.2*(structure(ne,inputs[:,0]-noise,nv)+structure(de,inputs[:,1]+step,dv))
    # 24 paired draws per batch. Both targets are in their own observation units.
    a,b=slice(0,24),slice(24,48)
    paired=energy(ne[a]-ne[b])/(nv[a]+nv[b])+energy(de[a]-de[b])/(dv[a]+dv[b])
    return basic.mean()+.25*paired.mean()


def restore(key,z,q,d):
    rule=design(key)[2]
    if rule=="second":
        return q
    if rule=="direct":
        return z+d
    if rule=="quarter":
        return z+.25*d
    return z+consistency(q-z,d)*(q-z)


class Recovery(nn.Module):
    def __init__(self,key,n):
        super().__init__()
        self.key=key
        design(key)
        self.base=Parent("NRE0",n)
        self.head=Transfer()

    def components(self,y,second=True):
        z,a,b=self.base.baseline(y,estimate=True)
        x=basis(y,z,a.mean(0),b.mean(0))
        noise,step=self.head(x)
        removed=rms(y)*noise
        q=self.base.baseline(y-removed) if second else None
        return z,q,rms(z)*step,removed

    def forward(self,y,*,omit=""):
        if omit=="prior":
            return self.base.baseline(y)
        if omit=="anchor":
            return self.base.base.unit.spectral.base(y)
        return restore(self.key,*self.components(y,design(self.key)[2] in ("second","local"))[:3])
