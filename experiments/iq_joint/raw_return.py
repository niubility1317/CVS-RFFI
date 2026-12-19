"""Receiver-robust recovery from literal IQ and complementary aligned detail."""
import torch
from torch import nn
import packet_diversity as pdv
import margin_transfer as risk
from native_detail import phase_tie,delay,rms
from panel import RAW_RETURN_ARMS as ARMS

RULES=("raw","detail","all","unanimous")
N=risk.N


def first(key):
    return ARMS[ARMS.index(key)//4*4]


def group(key):
    start=ARMS.index(first(key))
    return ARMS[start:start+4]


def config(key):
    g,j=divmod(ARMS.index(key),4)
    return dict(dense=True,conditional=True,twins=True,stress=g>0,
                reference=("natural","original","shifted","consensus")[g],rule=RULES[j])


def partition(a,d):
    # Split the innovation by relative energy, never by a fixed absolute amplitude.
    def energy(z):
        return z.reshape(len(z),16,-1).abs().square().mean(-1)
    v=energy(a)
    u=energy(d)
    share=u/(u+v+1.e-6*v.mean(1,True)+1.e-12)
    scale=share.mean(1,True)
    high=(share/(share+scale+1.e-7)).repeat_interleave(a.size(1)//16,1)
    return torch.stack((high*d,(1.-high)*d),1)


def candidates(y,a):
    raw=y/rms(y)*rms(a)
    zero=torch.zeros_like(y.real[:,:1])
    one,p=phase_tie(a,raw,zero)
    two,q=phase_tie(a,delay(raw,-24),1.-zero)
    aligned=torch.where(q>p,two,one)
    innovation=torch.maximum(p,q).sqrt()*(aligned-a)
    time=partition(a,innovation)
    bands=partition(torch.fft.fft(a),torch.fft.fft(innovation))
    spectrum=torch.fft.ifft(bands)
    return torch.cat((y[:,None],(a+.5*innovation)[:,None],a[:,None]+time,a[:,None]+spectrum),1)


def select(key,scores):
    rule=config(key)["rule"]
    value,harm,gain,fatal=scores.unbind(-1)
    value=value-.25*harm
    lower=value.mean(0)-value.std(0,unbiased=False)
    possible=(gain[:,:,0]-fatal[:,:,0])
    safe=possible.mean(0)>0.
    if rule=="raw":
        lower=lower[:,:1]
    if rule=="detail":
        lower[:,0]=-torch.inf
    if rule=="unanimous":
        safe=safe&(possible>0.).all(0)
        lower=lower.masked_fill((value<=0.).any(0),-torch.inf)
    best,index=lower.max(1)
    return torch.where(safe&(best>0.),index+1,0)


def choose(key,a,waves,scores):
    idx=select(key,scores)
    moved=waves[torch.arange(len(a),device=a.device),(idx-1).clamp_min(0)]
    return torch.where(idx[:,None]>0,moved,a),idx[:,None].float()


class Recovery(nn.Module):
    def __init__(self,key,n):
        super().__init__()
        first(key)
        self.key=key
        self.parent=pdv.Recovery("PDV4",n)
        self.risk=risk.Response()

    @torch.no_grad()
    def observe(self,y):
        base=self.parent
        z,opt,ctx=base.prepare(y)
        values=pdv.scores(base.head(ctx,opt[2]),opt[2])
        a=pdv.choose("PDV4",z,opt,values)[0]
        waves=candidates(y,a)
        x,d=risk.describe(ctx,a,waves-a[:,None],base.parent.library.dsp,absolute=waves)
        return a,waves,x,d

    @torch.no_grad()
    def proposals(self,y):
        a,waves,x,d=self.observe(y)
        return a,waves,risk.prediction(self.risk(x,d),config(self.key))

    def forward(self,y):
        return choose(self.key,*self.proposals(y))[0]
