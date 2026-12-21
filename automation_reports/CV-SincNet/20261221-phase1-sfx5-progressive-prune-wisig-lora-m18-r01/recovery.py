"""Standalone native complex-IQ inference for the OMD and PKD checkpoints."""
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

PERIOD = {256:20,8192:1024}
WIDTH, PATCH = 256, 16
ARMS = ("S3", "C3", "J2")

def power(z):
    return z.real.square() + z.imag.square()

def delay(z, lag):
    if lag > 0:
        return F.pad(z[..., :-lag], (lag, 0))
    if lag < 0:
        return F.pad(z[..., -lag:], (0, -lag))
    return z

def gradient(z):
    return F.pad(z[..., 1:] - z[..., :-1], (0, 1))

def iq(z):
    return torch.view_as_real(z).transpose(1, 2).contiguous()

def complex_pair(v):
    return torch.complex(v[:, 0], v[:, 1])

class Residual(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.op = nn.Sequential(nn.GroupNorm(8, width), nn.SiLU(),
            nn.Conv1d(width, width, 5, padding=2*dilation, dilation=dilation, groups=4),
            nn.GroupNorm(8, width), nn.SiLU(), nn.Conv1d(width, width, 1))

    def forward(self, x):
        return x + self.op(x)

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

def repeated_reference(y, period):
    """Predict each block from other complete blocks with complex least squares."""
    batch, n = y.shape
    blocks = F.pad(y, (0, (-n) % period)).reshape(batch, -1, period)
    gram = blocks @ blocks.conj().transpose(1, 2)
    energy = gram.diagonal(dim1=1, dim2=2).real.clamp_min(1e-7)
    alpha = gram / energy[:, None, :]
    corr = (power(gram) / (energy[:, :, None] * energy[:, None, :])).clamp_max(1.)
    valid = ~torch.eye(blocks.size(1), device=y.device, dtype=torch.bool)
    if n % period:
        # The incomplete tail can receive a prediction, but never serves as a donor.
        valid[:, -1] = False
    weight = corr.square() * valid
    line = (weight * alpha) @ blocks
    reference = (line + .05 * blocks) / (.05 + weight.sum(-1, keepdim=True))
    confidence = weight.amax(-1, keepdim=True).expand_as(blocks.real)
    return reference.reshape(batch, -1)[:, :n], confidence.reshape(batch, -1)[:, :n]

class RepeatCorrection(nn.Module):
    """Learn a local complex innovation filter in the native observation frame."""
    def __init__(self, bounded=False):
        super().__init__()
        self.bounded = bounded
        self.kernel = nn.Sequential(nn.Conv1d(14, 48, 7, padding=3),
            *[Residual(48, d) for d in (1, 4, 16, 64)], nn.Conv1d(48, 6, 1))
        nn.init.zeros_(self.kernel[-1].weight)
        nn.init.zeros_(self.kernel[-1].bias)

    def forward(self, y, s):
        ref, confidence = repeated_reference(y, PERIOD[int(y.shape[1])])
        innovation = ref - s
        scalar = torch.stack((confidence, power(innovation).log1p(),
                              power(y - s).log1p(), power(ref).log1p()), dim=1)
        inputs = torch.cat((iq(y), iq(s), iq(ref), iq(y - s), iq(innovation), scalar), 1)
        v = self.kernel(inputs).tanh()
        left, center, right = torch.complex(v[:, ::2], v[:, 1::2]).unbind(1)
        if self.bounded:
            # Compare the size of the proposed change with the observed denoising residual.
            local = F.avg_pool1d(torch.stack((power(y - s), power(innovation)), 1),
                                 kernel_size=17, stride=1, padding=8, count_include_pad=False)
            ratio = ((local[:, 0] + 1e-6) / (local[:, 1] + 1e-6)).clamp_max(1.)
            innovation = innovation * ratio.sqrt() * confidence.sqrt().sqrt()
        return s + .9 * center * innovation + .25 * (
            left * delay(innovation, 1) + right * delay(innovation, -1))

def filter3(coeff, delta):
    left, center, right = coeff.unbind(1)
    return center * delta + .25 * (left * delay(delta, 1) + right * delay(delta, -1))

def remove_overlap(raw, predicted):
    """Local complex projection, regularized where neither correction is reliable."""
    cross = raw * predicted.conj()
    stats = torch.stack((cross.real, cross.imag, power(predicted), power(raw)), 1)
    a, b, g, r = F.avg_pool1d(stats, 17, stride=1, padding=8,
                              count_include_pad=False).unbind(1)
    proj = torch.complex(a, b) / (g + .001*r + 1e-8)
    return raw - proj * predicted

class DualCorrection(nn.Module):
    def __init__(self, arm):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(arm)
        self.arm = arm
        self.spectral = None
        self.register_buffer("operator", torch.zeros(WIDTH, WIDTH, dtype=torch.complex64))
        self.kernel = nn.Sequential(nn.Conv1d(14, 64, 7, padding=3),
            *[Residual(64, d) for d in (1, 4, 16, 32)], nn.Conv1d(64, 12, 1))
        nn.init.zeros_(self.kernel[-1].weight)
        nn.init.zeros_(self.kernel[-1].bias)

    def basis(self, raw, predicted):
        if self.arm == "C1":
            return raw, raw.conj()
        if self.arm == "C2":
            return predicted, predicted.conj()
        if self.arm == "C3":
            return predicted, raw
        return predicted, remove_overlap(raw, predicted)

    def components(self, y, z, timing, *, skip_spectral=False, adapter=None):
        p = timing.softmax(1)[:, 1:] if timing is not None else y.real.new_zeros(len(y), 1)
        aligned = y + p * (delay(y, -24) - y)
        prior = (aligned.reshape(-1, WIDTH) @ self.operator).reshape_as(y)
        missing = p * F.pad(torch.ones_like(y.real[:, -24:]), (y.size(1)-24, 0))
        rms = power(y).mean(1, True).clamp_min(1e-12).sqrt()
        raw, predicted = aligned - z, prior - z
        features = torch.cat([iq(v / rms) for v in (z, aligned, prior, raw, predicted, gradient(z))]
                             + [missing[:, None], p[:, :, None].expand(-1, 1, y.size(1))], 1)
        v = (self.kernel(features) if adapter is None else self.kernel(features,adapter=adapter)).tanh()
        a, b = torch.complex(v[:, ::2], v[:, 1::2]).chunk(2, dim=1)
        first, second = self.basis(raw, predicted)
        d1, d2 = filter3(a, first), filter3(b, second)
        if self.spectral is not None and not skip_spectral:
            u, v = self.spectral(z / rms, predicted / rms, raw / rms)
            d1, d2 = d1 + rms * u, d2 + rms * v
        return d1, d2

    def forward(self, y, z, timing, omit="", *, adapter=None):
        # The kernel sees both contexts even when a single output contribution is removed.
        d1, d2 = self.components(y, z, timing, skip_spectral=omit == "spectral",adapter=adapter)
        if omit != "primary":
            z = z + d1
        if omit != "secondary":
            z = z + d2
        return z

class SpectralInnovation(nn.Module):
    """Shared complex transfer estimates. No absolute phase or dataset feature."""
    def __init__(self, arm):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(arm)
        self.use_first = arm != "J2"
        self.use_second = arm != "J1"
        self.register_buffer("window", torch.sin((torch.arange(256)+.5)*math.pi/256))
        self.transfer = nn.Sequential(
            nn.Conv2d(12, 32, 3, padding=1), nn.GroupNorm(4,32), nn.SiLU(),
            nn.Conv2d(32, 32, 3, padding=(1,3), dilation=(1,3)), nn.SiLU(),
            nn.Conv2d(32, 32, 3, padding=(2,1), dilation=(2,1)), nn.SiLU(),
            nn.Conv2d(32, 2, 1))
        nn.init.zeros_(self.transfer[-1].weight)
        nn.init.zeros_(self.transfer[-1].bias)

    def analysis(self, x):
        frames = F.pad(x, (128,128)).unfold(1,256,128) * self.window
        return torch.fft.fftshift(torch.fft.fft(frames, norm="ortho"), dim=-1)

    def synthesize(self, f):
        frames = torch.fft.ifft(torch.fft.ifftshift(f, dim=-1), norm="ortho") * self.window
        return (frames[:, :-1, 128:] + frames[:, 1:, :128]).flatten(1)

    @staticmethod
    def feature_maps(z, own, peer, role):
        feats = [(power(v)+1e-6).log() for v in (z, own, peer, z+own, z+peer)]
        for a, b in ((own, z), (peer, z), (own, peer)):
            cross = a * b.conj() / ((power(a)+1e-6)*(power(b)+1e-6)).sqrt()
            feats.extend((cross.real, cross.imag))
        feats.append(torch.full_like(feats[0], role))
        return torch.stack(feats, 1)

    def one(self, z, own, peer, role):
        h = .45 * self.transfer(self.feature_maps(z, own, peer, role)).tanh()
        return self.synthesize(own * torch.complex(h[:, 0], h[:, 1]))

    def forward(self, z, predicted, raw):
        base, first, second = (self.analysis(x) for x in (z, predicted, raw))
        a = self.one(base, first, second, 1.) if self.use_first else torch.zeros_like(z)
        b = self.one(base, second, first, -1.) if self.use_second else torch.zeros_like(z)
        return a, b

class QualityFilter(nn.Module):
    """Complex transfer on two residuals, invariant to global phase in the predictor."""
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(nn.Conv1d(12,96,1),*[Residual(96,d) for d in (1,2,4,8)])
        self.global_context = nn.Sequential(nn.AdaptiveAvgPool1d(1),nn.Conv1d(96,96,1),nn.SiLU())
        self.head = nn.Conv1d(96,4,1)
        self.transfer = nn.Sequential(nn.Conv1d(100,96,1),nn.SiLU(),nn.Conv1d(96,12,1))
        nn.init.zeros_(self.transfer[-1].weight)
        nn.init.zeros_(self.transfer[-1].bias)

    @staticmethod
    def summaries(y,s):
        # Individual packet and time block only. Do not use a batch average.
        def frame(v):
            return v.reshape(len(v),-1,64)
        parts = [frame(x) for x in (y,s,y-s,gradient(s),delay(y,1),delay(s,1))]
        energies = [power(x).mean(-1)+1e-7 for x in parts]
        features = [v.log() for v in energies[:4]]
        for i,j in ((0,1),(1,2),(0,4),(1,5)):
            cross = (parts[i]*parts[j].conj()).mean(-1)/(energies[i]*energies[j]).sqrt()
            features.extend((cross.real,cross.imag))
        return torch.stack(features,1)

    def forward(self,y,s):
        h = self.body(self.summaries(y,s))
        h = h+self.global_context(h)
        q = self.head(h)
        a = self.transfer(torch.cat((h,q),1)).tanh()
        w = F.interpolate(a,size=y.size(1),mode="linear",align_corners=False)
        kernels = torch.complex(w[:,::2],w[:,1::2]).chunk(2,1)
        def apply(k,x):
            return k[:,0]*x+.25*(k[:,1]*delay(x,1)+k[:,2]*delay(x,-1))
        # Direct correction is zero at initialization; no unconstrained IQ generation.
        return .08*apply(kernels[0],y-s)+.025*apply(kernels[1],gradient(s)),q.transpose(1,2)

def phase_tie(reference,other,shift,*,drift=True):
    # A frequency offset gives a phase ramp, not a different burst shape.
    c=reference*other.conj()
    local=c.reshape(len(c),-1,64).mean(2)
    offset=(local[:,1:]*local[:,:-1].conj()).mean(1,True)
    hz=torch.atan2(offset.imag,offset.real+1.e-7)/64.
    if drift:
        hz=hz*(1-shift)
    else:
        hz=torch.zeros_like(hz)
    angle=hz*torch.arange(c.size(1),device=c.device)
    rotation=torch.complex(angle.cos(),angle.sin())
    alpha=(c*rotation.conj()).sum(1,True)/power(other).sum(1,True).clamp_min(1.e-6)
    aligned=other*rotation*alpha
    coherence=power(aligned).mean(1,True)/power(reference).mean(1,True).clamp_min(1.e-7)
    return aligned,coherence.clamp(0,1)

def coherence(z,u):
    a=z.reshape(len(z),-1,64)
    b=u.reshape_as(a)
    num=power((a*b.conj()).sum(2))
    denom=power(a).sum(2)*power(b).sum(2)
    return (num/denom.clamp_min(1.e-12)).clamp(0.,1.)

def orientation(y,z):
    flags=torch.zeros_like(z[:,:1].real)
    direct,unshifted=phase_tie(z,y,flags)
    shifted,compensated=phase_tie(z,delay(y,-24),1.-flags)
    a=unshifted.square()
    b=compensated.square()
    global_p=b/(a+b+1.e-7)
    left=coherence(z,direct).square()+.25*a
    right=coherence(z,shifted).square()+.25*b
    local=(right/(left+right+1.e-7)).repeat_interleave(64,dim=1)
    return global_p,local

def tokens(w):
    q=w.reshape(w.size(0),w.size(1),-1,PATCH).transpose(1,2)
    return torch.view_as_real(q).flatten(2)

def decode(x, count):
    b, patches, _ = x.shape
    pairs = x.reshape(b, patches, count, 16, 2).transpose(1, 2).flatten(2, 3)
    return torch.complex(pairs[..., 0], pairs[..., 1])

def rms(z):
    return power(z).mean(-1,True).clamp_min(1.e-9).sqrt()

class Mix(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.norm = nn.LayerNorm(64)
        self.local = nn.Conv1d(64,64,5,padding=2*d,dilation=d,groups=64)
        self.gate = nn.Linear(3*64,2*64)
        self.out = nn.Linear(64,64)

    def forward(self,h):
        x = self.norm(h)
        y = self.local(x.transpose(1,2)).transpose(1,2)
        common = x.reshape(len(x),-1,16,64).mean(1,True).expand(-1,x.size(1)//16,-1,-1)
        u = self.gate(torch.cat((x,y,common.reshape_as(x)),2))
        return h+self.out(F.glu(u,dim=2))

class CompressedContext(nn.Module):
    def __init__(self,local,width):
        super().__init__()
        self.local = local
        self.encode = nn.Sequential(nn.Conv1d(14,96,8,4,2),Residual(96,1),Residual(96,4))
        self.decode = nn.Sequential(Residual(96,1),Residual(96,4),nn.ConvTranspose1d(96,12,8,4,2))
        self.width = width
        if width:
            self.slow = nn.Sequential(nn.Conv1d(96,width,8,4,2),
                                      *[Residual(width,d) for d in (1,4,16)])
            self.global_affine = nn.Sequential(nn.AdaptiveAvgPool1d(1),nn.Conv1d(width,width,1),
                                               nn.SiLU(),nn.Conv1d(width,2*width,1))
            self.up = nn.ConvTranspose1d(width,96,8,4,2)
            nn.init.zeros_(self.up.weight)
            nn.init.zeros_(self.up.bias)

    def forward(self,x):
        h = self.encode(x)
        if self.width:
            h = h+coarse(self,h)
        return self.local(x)+self.decode(h)

def coarse(kernel,h):
    value = kernel.slow(h)
    a,c = kernel.global_affine(value).chunk(2,1)
    return kernel.up(value*(1+.5*a.tanh())+c)

class Observable(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.base = NativeMeasurement("S3")
        self.repeat = RepeatCorrection(False)
        self.path = QualityFilter()
        self.context = DualCorrection("C3")
        self.context.spectral = SpectralInnovation("J2")
        self.context.kernel = CompressedContext(self.context.kernel,width)

    def parts(self,y,omit):
        z,s,timing = self.base.recover(y,True,omit,None if omit=="repeat" else self.repeat)
        state = None
        if self.path is not None and omit!="path":
            delta,state = self.path(y,s)
            p = timing.softmax(1)[:,1:] if timing is not None else 0.
            # Keep the physical target in the received frame. Move only its
            # predicted update into the same coordinate system as N5's prior.
            z = z + delta + p*(delay(delta,-24)-delta)
            s = s + delta
        if omit!="context":
            z = self.context(y,z,timing,omit)
        return z,s,timing,state


    def forward(self,y,*,aux=False,omit=""):
        z,s,timing,_ = self.parts(y,omit)
        return (z,s,timing) if aux else z

class Recovery(nn.Module):
    def __init__(self,length,depth,context_width):
        super().__init__()
        self.length = length
        self.base = Observable(context_width)
        timing = (96,64,32,16)[depth]
        self.base.base.shift[2] = nn.Linear(1152,timing)
        self.base.base.shift[4] = nn.Linear(timing,2)
        width = (64,48,32,16)[depth]
        self.edit = nn.Sequential(nn.Linear(162,64),Mix(1),Mix(4),Mix(8),nn.LayerNorm(64))
        self.corrections = nn.Linear(64,96)
        for block in self.edit[1:4]:
            block.gate = nn.Linear(192,2*width)
            block.out = nn.Linear(width,64)
        for name,block in self.named_modules():
            if isinstance(block,Residual):
                level = 1 if name.startswith("base.context.") else 2 if name.startswith("base.path.") else 3
                if level<=depth:
                    a = block.op[2]
                    k = a.in_channels//2
                    block.op[2] = nn.Conv1d(a.in_channels,k,a.kernel_size,a.stride,a.padding,a.dilation,a.groups)
                    block.op[3] = nn.GroupNorm(4,k)
                    block.op[5] = nn.Conv1d(k,a.in_channels,1)

    def details(self,y):
        z,_,timing = self.base(y,aux=True)
        p = timing.softmax(1)
        scale = rms(z)
        obs = y/rms(y)
        shifted = obs+p[:,1:]*(delay(obs,-24)-obs)
        u = z/scale
        local = tokens(torch.stack((u,obs,shifted,shifted-u,gradient(u)),1))
        h = self.edit(torch.cat((local,p[:,None].expand(-1,local.size(1),-1)),2))
        strength = orientation(y,z.detach())[0]
        blend = torch.stack((1-strength,strength,torch.ones_like(strength)),1)
        edits = .045*scale[:,None]*blend*decode(self.corrections(h),3)
        return z+edits.sum(1),z,edits,h

    def forward(self,y):
        if y.dtype!=torch.complex64 or y.ndim!=2 or y.shape[1]!=self.length:
            raise ValueError(f"Expected complex64 IQ shaped (batch, {self.length})")
        return self.details(y)[0]

DEPTH = {"PKD0":1,"PKD4":1,"PKD1":2,"PKD5":2,"PKD2":3,"PKD3":3,
         "PKD6":3,"PKD7":3,"PKD8":3,"OMD0":0,"OMD1":0,"OMD2":0,"OMD3":0}


def load_recovery(side, key, directory=None, device="cpu"):
    """Load only the specified standalone student and verify every state key."""
    length = {"wisig":256,"lora":8192}[side]
    depth = DEPTH[key]
    model = Recovery(length,depth,0 if key=="OMD3" else 64)
    folder = Path(directory) if directory is not None else Path(__file__).resolve().parent
    state = torch.load(folder/side/(key+".pt"),map_location="cpu",weights_only=True)
    model.load_state_dict(state,strict=True)
    return model.eval().requires_grad_(False).to(device)
