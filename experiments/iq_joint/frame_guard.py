"""Packet-local tight-frame residuals, with source-only decision protection."""
import torch
from torch import nn
from torch.nn import functional as F
from band_repair import rms, align
from panel import FRAME_GUARD_ARMS as KEYS

PARENT = "BTL1"
CONFIG = dict(zip(KEYS, ("wave", "guided", "protected", "protected_pair"), strict=True))


def group_keys(i):
    if i not in range(len(KEYS)):
        raise ValueError("Invalid fitted model")
    return (KEYS[i],)


def grouped(models, y):
    return {k: m(y) for k, m in models.items()}


class Frame(nn.Module):
    """Sine window on two staggered, disjoint tilings. Exact circular synthesis."""
    def __init__(self, width):
        super().__init__()
        self.width = width
        w = torch.sin(torch.pi * (torch.arange(width)+.5)/width)
        self.register_buffer("window", w, persistent=False)
        self.encoder = nn.Sequential(nn.Conv2d(8, 24, 1), nn.SiLU(),
                                     nn.Conv2d(24, 24, (1, 5), padding=(0, 2)), nn.SiLU(),
                                     nn.Conv2d(24, 24, (3, 1), padding=(1, 0)), nn.SiLU())
        self.readout = nn.Sequential(nn.Conv2d(48, 24, 1), nn.SiLU(), nn.Conv2d(24, 5, 1))
        nn.init.zeros_(self.readout[-1].weight)
        nn.init.zeros_(self.readout[-1].bias)

    def analysis(self, x):
        half = self.width//2
        seq = torch.cat((x, x[:, :half]), 1)
        return torch.fft.fft(seq.unfold(1, self.width, half)*self.window, norm="ortho")

    def synthesis(self, f):
        z = torch.fft.ifft(f, norm="ortho")*self.window
        return z[:, ::2].flatten(1)+z[:, 1::2].flatten(1).roll(self.width//2, dims=1)

    def forward(self, u, e):
        a, b = self.analysis(u), self.analysis(e)
        pa, pb = a.abs().square(), b.abs().square()
        cross = a.conj()*b
        ratio = cross/(pa+pb+.002)
        coherence = cross.mean(1, True)/(pa.mean(1, True)*pb.mean(1, True)+1.e-6).sqrt()
        code = torch.stack((pa.log1p(), pb.log1p(), (pa+.002).log()*.2,
                            (pb+.002).log()*.2, ratio.real, ratio.imag,
                            coherence.real.expand_as(pa), coherence.imag.expand_as(pa)), 1)
        h = self.encoder(code)
        channels = torch.cat((h, h.mean(2, True).expand_as(h)), 1)
        ar, ai, br, bi, trust = self.readout(channels).unbind(1)
        update = a*torch.complex(ar.tanh(), ai.tanh()) + b*torch.complex(br.tanh(), bi.tanh())
        return self.synthesis(update*trust.sigmoid())


class Recovery(nn.Module):
    def __init__(self, key, backbone, n):
        super().__init__()
        if key not in CONFIG or n not in (256, 8192):
            raise ValueError("Unexpected arm or native length")
        self.key, self.n = key, n
        self.backbone = backbone.eval().requires_grad_(False)
        self.frames = nn.ModuleList([Frame(32), Frame(128)])

    def correct(self, y, z):
        unit = z/rms(z)
        e = align(y/rms(y), unit)-unit
        return self.edit(z,unit,e)

    def edit(self, z, unit, e):
        d = .5*sum(frame(unit, e) for frame in self.frames)
        d = d-unit*(unit.conj()*d).mean(1, True)
        return z+rms(z)*d*(.08/rms(d)).clamp_max(1.)

    def forward(self, y):
        if y.dtype != torch.complex64 or y.ndim != 2 or y.size(1) != self.n:
            raise ValueError("Expected one native complex IQ packet per row")
        return self.correct(y, self.backbone(y))


def wave_error(z, x):
    u, c = z/rms(z), x/rms(x)
    return (u-align(c,u)).abs().square().mean(1)


def objective(k, z, x, base, clean_logits, base_logits, reader, y, pairs):
    # A batch contains two independent noise draws followed by clean anchors.
    if not 0 < 2*pairs < len(z):
        raise ValueError("Missing paired views or clean anchors")
    wave = wave_error(z, x).mean()
    move = ((z-base)/rms(base)).abs().square().mean()
    loss = wave + .20*move
    guided = protect = pair = wave.new_zeros(())
    if k != KEYS[0]:
        logits = reader(z)
        ref = clean_logits.softmax(1)
        conf, target = ref.max(1)
        guided = (conf*F.kl_div(logits.log_softmax(1), ref, reduction="none").sum(1)).mean()
        loss = loss + .12*guided
        if k in KEYS[2:]:
            with torch.no_grad():
                keep = base_logits.argmax(1)==target
                repaired = keep & (reader(y).argmax(1)!=target)
                weight = keep.float()+repaired.float()
            def margin(a):
                own = a.gather(1, target[:, None])
                return own.flatten()-a.scatter(1, target[:, None], -torch.inf).amax(1)
            protect = (weight*(margin(base_logits).clamp_max(1.)-margin(logits)).relu().square()).mean()
            loss = loss + .04*protect
        if k == KEYS[3]:
            scores = logits[:2*pairs]
            a, b = (scores-scores.mean(1, True)).chunk(2)
            pair = (a-b).square().mean()
            loss = loss + .012*pair
    return loss, torch.stack((loss, wave, move, guided, protect, pair)).detach()
