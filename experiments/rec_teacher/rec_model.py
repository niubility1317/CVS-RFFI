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
    def __init__(self, side, h=512, depth=12):
        super().__init__()
        self.side = side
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
        self.register_buffer("axis", torch.arange(self.n).float()/1024)

    def encode(self, x):
        if not x.is_complex() or x.ndim != 2 or x.shape[1] != self.n:
            raise ValueError("expected native complex IQ")
        x = unit(x)
        y = x
        if self.side == "lora":
            # Estimate the residual phase advance from eight repeated chirps.
            c = (x[:, 1024:]*x[:, :-1024].conj()).mean(1, keepdim=True)
            phase = -c.angle()*c.abs().clamp(max=1)*self.axis
            y = x*torch.polar(torch.ones_like(phase), phase)
        freq = torch.fft.fft(y, norm="ortho")
        diff = F.pad(y[:, 1:]*y[:, :-1].conj(), (1, 0))
        u = torch.cat([pairs(t.reshape(len(x), 32, -1)) for t in (y, diff, freq)], 2)
        z = self.encoder(self.stem(u)+self.pos)
        pool = z.mean(1)
        return x, y, freq, z, self.propagation(pool), self.session(pool)

    def decode(self, ctx, code=None):
        x, y, freq, z, ph, rx = ctx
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
        out = unit(x+gain[:, 3:4]*(full-x))
        return out, (y, base, time, full), gain

    def forward(self, x):
        return self.decode(self.encode(x))[0]


def load_teacher(path, device="cpu"):
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = Teacher(state["side"])
    model.load_state_dict(state["teacher"], strict=True)
    return model.to(device).eval().requires_grad_(False)
