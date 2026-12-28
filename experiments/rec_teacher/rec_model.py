"""Aligned single-packet PAGR teacher. No simulation variables enter inference."""
import torch
from torch import nn
from torch.nn import functional as F


def unit(x):
    return x / x.abs().square().mean(-1, keepdim=True).clamp_min(1e-12).sqrt()


def distance(z, x):
    # Only the common phase is a nuisance. Keep all relative sample phases.
    a, b = unit(z), unit(x)
    c = (a*b.conj()).mean(-1)
    return 2*(1-c.abs()).clamp_min(0)


def pairs(x):
    return torch.view_as_real(x).flatten(-2)


def iq(x):
    x = x.float().contiguous()
    return torch.view_as_complex(x.view(len(x), -1, 2))


class Block(nn.Module):
    def __init__(self, h):
        super().__init__()
        self.norm = nn.LayerNorm(h)
        self.local = nn.Conv1d(h, h, 5, padding=2, groups=4)
        self.ff = nn.Sequential(nn.Linear(h, 4*h), nn.GELU(), nn.Linear(4*h, h))

    def forward(self, x):
        z = self.norm(x)
        return x + .25*(self.local(z.transpose(1, 2)).transpose(1, 2) + self.ff(z))


class Teacher(nn.Module):
    def __init__(self, side, h=512, depth=12, arm="BASE"):
        super().__init__()
        self.side = side
        self.arm = arm
        self.n = {"wisig": 256, "lora": 8192}[side]
        width = self.n//32
        self.stem = nn.Linear(6*width, h)
        self.pos = nn.Parameter(.01*torch.randn(1, 32, h))
        self.encoder = nn.Sequential(*[Block(h) for _ in range(depth//2)], nn.LayerNorm(h))
        self.propagation = nn.Sequential(nn.Linear(h, 128), nn.SiLU(), nn.Linear(128, 64), nn.LayerNorm(64))
        self.session = nn.Sequential(nn.Linear(h, 64), nn.SiLU(), nn.Linear(64, 32))
        self.filter = nn.Linear(64, 2*64)
        self.condition = nn.Linear(96, 2*h)
        self.editor = nn.Sequential(nn.Linear(h+2*width, h),
                                    *[Block(h) for _ in range(depth//2)], nn.LayerNorm(h))
        self.local = nn.Linear(h, 2*width)
        self.spectral = nn.Linear(h, 2*width)
        self.route = nn.Linear(96, 4)
        for layer in (self.local, self.spectral, self.filter, self.route):
            nn.init.normal_(layer.weight, std=.001)
            nn.init.zeros_(layer.bias)
        if arm=="SAFE":
            self.benefit = nn.Linear(96,1)
            nn.init.zeros_(self.benefit.weight)
            nn.init.constant_(self.benefit.bias,1.5)
        self.register_buffer("axis", torch.arange(self.n).float()/1024)

        m = 256 if side=="wisig" else 1024
        self.register_buffer("basis",torch.zeros(m,128,dtype=torch.complex64))
        self.register_buffer("power",torch.zeros(128))

    def frame(self,x,lag):
        # Resolve the integer chirp-rate ambiguity with the dominant training direction.
        u = x
        if self.side=="lora":
            match = torch.fft.fft(x*self.basis[:,0].repeat(8))
            peaks = match.abs()
            # Use the first near-maximum for nearly tied harmonics across FFT batch plans.
            bins = (peaks >= peaks.amax(1,keepdim=True)*(1-1e-5)).int().argmax(1,keepdim=True)
            coarse = ((bins+self.n//2)%self.n-self.n//2)/8
            fraction = lag.angle()/(2*torch.pi)
            cycles = fraction+(coarse-fraction).round().clamp(-3,3)
            phase = -2*torch.pi*cycles*self.axis
            u = x*torch.polar(torch.ones_like(phase),phase)
        wave = u.reshape(len(u),-1,self.basis.shape[0])
        a = (wave*self.basis[:,0]).mean((1,2))[:,None]
        rotation = torch.polar(torch.ones_like(a.real),a.angle())
        u = u*rotation.conj()
        power = torch.fft.fft(u,norm="ortho").abs().square()
        noise = power.kthvalue(self.n//10+1,dim=1,keepdim=True).values/.10536
        return u, rotation, noise

    def shrink(self, x, noise):
        # Keep orthogonal innovations, with stronger damping at a high noise floor.
        block = x.reshape(len(x),-1,self.basis.shape[0])
        floor = .022 if self.side=="wisig" else .00025
        variance = (noise-floor).clamp(0.,1.)
        gain = self.power/(self.power+variance+.0000001)
        coeff = block@self.basis
        corr = ((coeff*(1-gain[:,None,:]))@self.basis.mH)
        tail = block-coeff@self.basis.mH
        weight = variance/(variance+(.006 if self.side=="wisig" else .0005))
        return unit((block-.7*(corr+weight[:,:,None]*tail)).flatten(1))

    def encode(self, x):
        if not x.is_complex() or x.ndim != 2 or x.shape[1] != self.n:
            raise ValueError("expected native complex IQ")
        x = unit(x)
        y = x
        original = x
        rotation = torch.ones_like(y[:,:1])
        noise = torch.zeros_like(rotation.real)
        c = None
        if self.side == "lora":
            # Estimate the residual phase advance from eight repeated chirps.
            c = (x[:, 1024:]*x[:, :-1024].conj()).mean(1, keepdim=True)
            phase = -c.angle()*c.abs().clamp(max=1)*self.axis
            y = x*torch.polar(torch.ones_like(phase), phase)
        if self.arm != "BASE":
            y,rotation,noise = self.frame(x,c)
            x = y
            if self.arm != "FRAME":
                y = self.shrink(y,noise)
        freq = torch.fft.fft(y, norm="ortho")
        diff = F.pad(y[:, 1:]*y[:, :-1].conj(), (1, 0))
        u = torch.cat([pairs(t.reshape(len(x), 32, -1)) for t in (y, diff, freq)], 2)
        z = self.encoder(self.stem(u)+self.pos)
        pool = z.mean(1)
        return x, y, freq, z, self.propagation(pool), self.session(pool), rotation, noise, original

    def decode(self, ctx, code=None):
        x, y, freq, z, ph, rx, rotation, noise, original = ctx
        if code is not None:
            ph = code
        cues = torch.cat([ph, rx], 1)
        gain = self.route(cues).float().sigmoid()
        response = self.filter(ph).float().view(len(x), 2, 64).tanh()
        response = F.interpolate(response, size=self.n, mode="linear", align_corners=False)
        corr = torch.fft.ifft(freq*torch.complex(*response.unbind(1)), norm="ortho")
        base = y+gain[:, :1]*corr
        scale, bias = self.condition(cues).chunk(2, dim=1)
        feat = z*(1+.2*scale[:, None].tanh())+.2*bias[:, None]
        local = self.editor(torch.cat([feat, pairs(base.reshape(len(x), 32, -1))], 2))
        time = base + gain[:, 1:2]*iq(self.local(local))
        delta = iq(self.spectral(local).float().tanh())
        full = time + gain[:, 2:3]*torch.fft.ifft(freq*delta, norm="ortho")
        amount = gain[:,3:4]
        if self.arm not in ("BASE","FRAME","SHRINK"):
            lower, knee = (.012,.035) if self.side=="wisig" else (.0004,.008)
            energy = (noise-lower).clamp_min(0)
            amount = amount*energy/(energy+knee)
        out = unit(x+amount*(full-x))*rotation
        if self.arm not in ("BASE","FRAME","SHRINK"):
            out = torch.where(noise<=lower,original,out)
        if self.arm=="SAFE":
            benefit = self.benefit(cues).float().sigmoid()
            # Work in the estimated packet reference frame before interpolation.
            donor = x*rotation if self.side=="lora" else original
            out = unit(donor+benefit*(out-donor))
            if self.side=="lora":
                out = torch.where(noise<=lower,original,out)
            gain = torch.cat([gain,benefit],1)
        return out, tuple(t*rotation for t in (y,base,time,full)), gain

    def forward(self, x):
        return self.decode(self.encode(x))[0]


def load_teacher(path, device="cpu"):
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = Teacher(state["side"],arm=state["arm"])
    model.load_state_dict(state["teacher"], strict=True)
    return model.to(device).eval().requires_grad_(False)
