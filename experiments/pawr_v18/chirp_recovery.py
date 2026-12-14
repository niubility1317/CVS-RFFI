"""Packet-local full-rate LoRa recovery. No classifier, receiver ID or channel ID at inference."""
import math
import torch
from torch import nn
from torch.nn import functional as F


class Residual(nn.Module):
    def __init__(self, dilation):
        super().__init__()
        self.net = nn.Sequential(nn.Conv1d(32,32,5,padding=2*dilation,dilation=dilation),
                                 nn.GroupNorm(4,32),nn.SiLU(),nn.Conv1d(32,32,1))

    def forward(self, x):
        return x + .35*self.net(x)


class ChirpRecovery(nn.Module):
    """Reconstruct complex samples in the observed phase frame, including both edges."""
    def __init__(self):
        super().__init__()
        f = torch.fft.fftfreq(8192).abs()
        self.register_buffer("outband",f>.24)
        masks = [torch.sigmoid((f-cut)/width) for cut,width in ((.156,.015),(.076,.006))]
        self.register_buffer("stop",torch.stack(masks))
        t = torch.arange(1024,dtype=torch.float64)/1e6
        self.register_buffer("reference",torch.exp(2j*math.pi*125000*(t.square()/.002048-t/2)).cfloat())
        self.register_buffer("time",torch.arange(1024,dtype=torch.float32))
        self.register_buffer("position",torch.linspace(-1.,1.,1024))
        self.register_buffer("first",(torch.arange(8)==0).float()[None,:,None])
        self.gates = nn.Sequential(nn.Linear(7,32),nn.SiLU(),nn.Linear(32,32),nn.SiLU(),nn.Linear(32,4))
        self.encoder = nn.Sequential(nn.Conv1d(14,32,9,stride=4,padding=4),nn.GroupNorm(4,32),nn.SiLU(),
                                     *[Residual(d) for d in (1,3,9,21,1)])
        self.mix = nn.Conv1d(64,32,1)
        self.decode = nn.Conv1d(32,8,5,padding=2)
        nn.init.zeros_(self.decode.weight)
        nn.init.zeros_(self.decode.bias)
        with torch.no_grad():
            self.gates[-1].bias.copy_(torch.tensor([.8,-.6,-.3,-.6]))

    @torch.no_grad()
    def align(self, y):
        z = y.view(-1,8,1024)*self.reference.conj()
        k = torch.fft.fft(z,n=4096).abs().argmax(-1)
        freq = 2*math.pi*((k+2048)%4096-2048)/4096
        base = z*torch.exp(-1j*freq[...,None]*self.time)
        slope = (base[...,96:]*base[...,:-96].conj()).mean(-1).angle()/96
        phase = self.reference*torch.exp(1j*(freq+slope.clamp(-math.pi/4096,math.pi/4096))[...,None]*self.time)
        dc = (y.view_as(phase)*phase.conj()).mean(-1,keepdim=True)
        unit = torch.where(dc.abs()>1e-7,dc/dc.abs().clamp_min(1e-7),torch.ones_like(dc))
        return phase*unit,dc.abs()

    def forward(self, raw):
        if raw.ndim!=2 or raw.shape[1]!=8192 or raw.dtype!=torch.complex64:
            raise ValueError("Expect one complex64 8192-sample vector per packet")
        rms = raw.abs().square().mean(1,True).clamp_min(1e-16).sqrt()
        y = raw/rms
        spectrum = torch.fft.fft(y,norm="ortho")
        floor = spectrum[:,self.outband].abs().square().mean(-1,True).clamp_min(1.e-9)
        high,wide = torch.fft.ifft(spectrum[:,None]*self.stop,norm="ortho").unbind(1)
        phase,level = self.align(y)
        aligned = y.view_as(phase)*phase.conj()
        slow = (y-wide).view_as(phase)*phase.conj()
        avg = slow[:,1:7].mean(1,True)
        q = torch.cat([floor.log()/8,high.abs().square().mean(1,True).clamp_min(1e-9).log()/8,
                       wide.abs().square().mean(1,True).clamp_min(1e-9).log()/8,
                       level.mean(1),level.std(1),(slow[:,0:1]-avg).abs().mean(2),
                       (slow[:,1:7]-avg).abs().mean((1,2))[:,None]],1)
        g = torch.sigmoid(self.gates(q))
        # Estimate spectral corrections with smooth transitions; no hard pass/reject on scene.
        protect = (floor/(floor+.0012)).sqrt()
        band = -protect*(g[:,0:1]*high+g[:,1:2]*(wide-high))
        effect = (aligned-1,slow-1,avg.expand_as(slow)-1,slow-avg,
                  high.view_as(phase)*phase.conj())
        aux = [self.first.expand_as(slow.real),self.position.expand_as(slow.real),
               q[:,0,None,None].expand_as(slow.real),level.expand_as(slow.real)]
        feats = torch.stack([a for z in effect for a in (z.real,z.imag)]+aux,2)
        h = self.encoder(feats.flatten(0,1))
        pooled = h.view(len(y),8,32,-1)[:,1:7].mean(1,True).expand(-1,8,-1,-1)
        z = self.decode(F.silu(self.mix(torch.cat((h,pooled.flatten(0,1)),1))))
        z = z.view(len(y),8,2,4,256).transpose(-1,-2).reshape(len(y),8,2,1024)
        edit = torch.complex(z[:,:,0].tanh(),z[:,:,1].tanh())
        # Separate first-chirp dynamics and coherent plateau corrections.
        trust = g[:,2,None,None]*self.first+g[:,3,None,None]*(1-self.first)
        detail = (trust*phase*edit).flatten(1)*(.012+.65*floor.sqrt())*protect
        return raw+band*rms, raw+detail*rms, raw+(band+detail)*rms
