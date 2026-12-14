"""Same native processing on both domains. All inputs to infer are the current packet."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from iq_inverse import power, iq, complex_pair, delay, gradient, Residual

ARMS = ("S1","S2","S3","S4")
RUN = "20261215-phase1-iq-measurement-wisig-lora-m8-r04"
SEED = 2026121511
STEPS = 6000


class Spectrum(nn.Module):
    """Two overlap-add resolutions. Predict signed real increments on the observed complex spectrum."""
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(5,24,3,padding=1),nn.SiLU(),
                    nn.Conv2d(24,32,3,padding=1),nn.GroupNorm(4,32),nn.SiLU(),
                    nn.Conv2d(32,32,3,padding=(1,2),dilation=(1,2)),nn.SiLU(),
                    nn.Conv2d(32,1,1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        for n in (64,256):
            self.register_buffer(f"win{n}",torch.sin((torch.arange(n)+.5)*math.pi/n))

    def forward(self,y,n):
        hop=n//2
        win=getattr(self,f"win{n}")
        frames=F.pad(y,(hop,hop)).unfold(1,n,hop)
        f=torch.fft.fft(frames*win,norm="ortho")
        p=power(f)
        logp=torch.log(p+1e-7)
        prev=F.pad(f[:,:-1],(0,0,1,0))
        coherence=f*prev.conj()/((p+1.e-6)*(power(prev)+1.e-6)).sqrt()
        features=torch.stack((logp,logp-logp.mean(2,True),logp-logp.mean(1,True),
                              coherence.real,coherence.imag),1)
        change=.98*self.net(features)[:,0].tanh()
        parts=torch.fft.ifft(f*change,norm="ortho")*win
        return (parts[:,:-1,hop:]+parts[:,1:,:hop]).flatten(1)


class NativeMeasurement(nn.Module):
    def __init__(self,arm):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(arm)
        self.arm=arm
        self.gain=Spectrum()
        if arm!="S1":
            self.fir=nn.Sequential(nn.Conv1d(6,48,7,padding=3),Residual(48,1),
                       Residual(48,4),Residual(48,16),nn.Conv1d(48,6,1))
            nn.init.zeros_(self.fir[-1].weight)
            nn.init.zeros_(self.fir[-1].bias)
        if arm in ("S3","S4"):
            self.align=nn.Sequential(nn.Conv1d(6,96,8,stride=4,padding=2),
                *[Residual(96,d) for d in (1,2,4,8,16,32,8)])
            self.shift=nn.Sequential(nn.AdaptiveAvgPool1d(12),nn.Flatten(),
                                    nn.Linear(96*12,96),nn.SiLU(),nn.Linear(96,2))
            self.correct=nn.Conv1d(96,8,1)
            nn.init.zeros_(self.correct.weight)
            nn.init.zeros_(self.correct.bias)

    def forward(self,z,*,aux=False,omit=""):
        return self.recover(z,aux,omit,None)

    def recover(self,z,aux,omit,refiner):
        if not z.is_complex() or z.ndim!=2 or z.shape[1] not in (256,8192):
            raise ValueError("Expected complex native single-packet inputs")
        scale=power(z).mean(1,True).clamp_min(1e-12).sqrt()
        y=z/scale
        s=y
        if omit!="spectrum":
            s=s+.5*(self.gain(y,64)+self.gain(y,256))
        if self.arm!="S1" and omit!="fir":
            # Local complex filter reads both native and spectral observations.
            a=self.fir(torch.cat((iq(y),iq(s),iq(gradient(y))),1)).tanh()
            c=torch.complex(a[:,::2],a[:,1::2])
            s=s+.10*(c*torch.stack((delay(s,1),s,delay(s,-1)),1)).sum(1)
        if refiner is not None:
            s=refiner(y,s)
        logits=None
        x=s
        if self.arm in ("S3","S4") and omit!="time":
            h=self.align(torch.cat((iq(y),iq(s),iq(s*delay(s,24).conj())),1))
            logits=self.shift(h)
            p=logits.softmax(1)[:,1:]
            # Only the shifted coordinate has missing samples at the end of the aperture.
            shifted=delay(s,-24)
            corr=self.correct(h).reshape(len(z),2,4,-1).transpose(2,3).flatten(2)
            x=s+p*(shifted-s+1.25*complex_pair(corr.tanh()))
        if aux:
            return x*scale,s*scale,logits
        return x*scale


def physical_loss(wave,s_hat,logits,y,x,s,offset):
    # The common harm to remove is the *added* disturbance. Preserve the
    # received phase coordinate wherever the simulator has already aligned it.
    truth=s
    loss=power(s_hat-s).mean()
    if logits is not None:
        truth=torch.where(offset[:,None].bool(),x,s)
        loss=loss+.6*power(wave-truth).mean()+.16*F.cross_entropy(logits,offset)
    k=len(x)//2
    target_diff=truth[:k]-truth[k:]
    out_diff=wave[:k]-wave[k:]
    delta=power(out_diff-target_diff).mean(1)/power(target_diff).mean(1).clamp_min(.01)
    same=(power(x-y).mean(1)<1e-10).float()
    return loss+.12*delta.mean()+.08*power(gradient(wave)-gradient(truth)).mean()+2.*(
        same*power(wave-x).mean(1)).mean()
