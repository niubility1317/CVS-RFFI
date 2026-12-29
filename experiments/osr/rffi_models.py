"""CPAR (Zheng et al., sections 3–4) and JRFFP-SC (Cai et al., Fig. 3, Alg. 1).
Each training call starts from scratch on a single registered 5-shot prefix.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F


class ComplexConv(nn.Module):
    """Real block representation of a complex linear convolution, no DC offset."""
    def __init__(self, inc, out, kernel):
        super().__init__()
        self.kernel = nn.Parameter(torch.empty(2, out, inc, kernel))
        nn.init.normal_(self.kernel, std=(2 * inc * kernel) ** -.5)

    def forward(self, x):
        a, b = self.kernel.unbind()
        w = torch.cat((torch.cat((a, -b), 1), torch.cat((b, a), 1)))
        return F.conv1d(x, w, padding=w.shape[-1] // 2)


class ComplexBN(nn.Module):
    """Per-channel 2x2 whitening with running moments and symmetric affine map."""
    def __init__(self, width):
        super().__init__()
        self.register_buffer("means", torch.zeros(2, width))
        self.register_buffer("cov", torch.tensor([[1.], [0.], [1.]]).expand(3, width).clone())
        self.gamma = nn.Parameter(self.cov.clone() / math.sqrt(2))
        self.beta = nn.Parameter(self.means.clone())

    def forward(self, x):
        r, i = x.chunk(2, dim=1)
        if self.training:
            mu = x.mean((0, 2)).view(2, -1)
            r, i = r - mu[0, :, None], i - mu[1, :, None]
            cov = torch.stack([z.mean((0, 2)) for z in (r*r, r*i, i*i)])
            with torch.no_grad():
                self.means.lerp_(mu, .1)
                self.cov.lerp_(cov, .1)
        else:
            r, i = r - self.means[0, :, None], i - self.means[1, :, None]
            cov = self.cov
        a, b, d = cov.unbind()
        a, d = a + 1e-5, d + 1e-5
        s = (a*d - b*b).clamp_min(1e-12).sqrt()
        den = s * (a + d + 2*s).sqrt()
        u, v, w = (d+s)/den, -b/den, (a+s)/den
        g, h, j = self.gamma.unbind()
        real = (g*u+h*v)[:, None]*r + (g*v+h*w)[:, None]*i
        imag = (h*u+j*v)[:, None]*r + (h*v+j*w)[:, None]*i
        return torch.cat((real, imag), 1) + self.beta.reshape(-1, 1)


class ModReLU(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(width, 1))

    def forward(self, x):
        r, i = x.chunk(2, 1)
        mag = (r*r + i*i + 1e-8).sqrt()
        scale = F.relu(mag + self.bias) / mag
        return torch.cat((scale*r, scale*i), 1)


class Block(nn.Module):
    def __init__(self, a, b, k):
        super().__init__()
        self.branch = nn.Sequential(ComplexConv(a,b,k), ComplexBN(b), ModReLU(b),
                                    ComplexConv(b,b,k), ComplexBN(b))
        self.skip = nn.Sequential(ComplexConv(a,b,1), ComplexBN(b))
        self.act = ModReLU(b)

    def forward(self, x):
        return F.avg_pool1d(self.act(self.branch(x) + self.skip(x)), 2)


class CPAR(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(ComplexConv(1,24,7), ComplexBN(24), ModReLU(24),
                                  nn.AvgPool1d(2), Block(24,36,5), Block(36,48,5),
                                  Block(48,72,3), nn.AdaptiveAvgPool1d(1), ComplexConv(72,128,1))

    def forward(self, x):
        r, i = self.body(x).squeeze(-1).chunk(2, 1)
        return F.normalize((r*r + i*i + 1e-12).sqrt(), dim=1)


def augment(x, views, mixed, profile='paper'):
    """Order is sample then view. Strong/weak choice is independent per view."""
    x = x.repeat_interleave(views, dim=0)
    t = torch.rand(5, len(x), 1, device=x.device)
    strong = (t[0] < .5) & mixed
    shift = torch.where(strong, (t[1]*33).long()-16, (t[1]*9).long()-4)
    index = (torch.arange(x.shape[-1], device=x.device) - shift) % x.shape[-1]
    r, i = x.gather(2, index[:, None].expand(-1,2,-1)).unbind(1)
    phase = 2*math.pi*t[2]
    c, s = phase.cos(), phase.sin()
    gain = torch.where(strong, .75 + .60*t[3], .92 + .16*t[3])
    y = torch.stack((r*c-i*s, r*s+i*c), 1)*gain[:, None]
    snr = 6*t[4] + 4*(~strong)
    if profile=='high_snr':
        snr = 12*t[4]+12+12*(~strong)
    elif profile!='paper':
        raise ValueError('Unknown augmentation profile')
    std = (y.square().mean((1,2), keepdim=True) * 10**(-snr[:,None]/10)).sqrt()
    return y + std*torch.randn_like(y)


def prototypes(z, kappa):
    center = F.normalize(z.mean((1,2)), dim=1)
    scale = (1-(z*center[:,None,None]).sum(-1)).mean((1,2))
    avg = scale.mean()
    return center, torch.clamp(scale, avg/kappa, avg*kappa).clamp_min(1e-6)


def distance(z, center, scale):
    return (1 - z @ center.T).clamp_min(0) / scale


def cpar_calibrate(weak, mixed, cfg):
    """LOSO removes the entire physical shot (all weak views) in every class."""
    scores = []
    for j in range(weak.shape[1]):
        kept = [i for i in range(weak.shape[1]) if i != j]
        bank = prototypes(weak[:,kept], cfg['kappa'])
        scores.append(distance(mixed[:,j].flatten(0,1), *bank).amin(1))
    tau = torch.quantile(torch.cat(scores), cfg['quantile'])
    return (*prototypes(weak, cfg['kappa']), tau)


def encode(model, x):
    return torch.cat([model(chunk) for chunk in x.split(128)])


def paired_loss(logits, y, weight, smoothing=0.):
    original, satellite = F.cross_entropy(logits,y,reduction='none',label_smoothing=smoothing).chunk(2)
    return original.mean() + weight*satellite.mean()


def fit_cpar(x, n, cfg, views, weight):
    model = CPAR().to(x.device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    v, t = cfg['weak_views'], cfg['temperature']
    y = torch.arange(n, device=x.device).repeat_interleave(5)
    labels = torch.cat([y.repeat_interleave(v), y, y])
    index = torch.arange(len(x),device=x.device)
    exposure = torch.zeros(6,dtype=torch.long,device=x.device)
    diag = torch.eye(len(labels), dtype=torch.bool, device=x.device)
    positives = (labels[:,None] == labels) & ~diag
    for step in range(1, cfg['steps']+1):
        scene = torch.randint(6,(len(x),),device=x.device)
        exposure.scatter_add_(0,scene,torch.ones_like(scene))
        train = torch.cat([x,views[index,scene]])
        z = model(torch.cat([augment(x,v,False), augment(train,1,True)]))
        p = F.normalize(z[:-len(train)].view(n,5,v,-1).mean((1,2)), dim=1)
        ce = paired_loss(z[-len(train):] @ p.T / t, y.repeat(2), weight, cfg['smoothing'])
        logits = (z @ z.T / t).masked_fill(diag, -torch.inf)
        sup = -(F.log_softmax(logits,1).masked_fill(~positives,0).sum(1)/positives.sum(1)).mean()
        loss = ce + sup
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 100 == 0 or step == cfg['steps']:
            print("CPAR", n, step, float(ce.detach()), float(sup.detach()), flush=True)
            if not torch.isfinite(loss):
                raise ValueError("Non-finite CPAR loss")
    model.eval()
    with torch.no_grad():
        weak = encode(model, augment(x,v,False)).view(n,5,v,-1)
        m = cfg['cal_views']
        mixed = encode(model, augment(x,m,True)).view(n,5,m,-1)
        center, scale, tau = cpar_calibrate(weak, mixed, cfg)
    return dict(model=model.state_dict(), center=center, scale=scale, tau=tau, sat_exposure=exposure.tolist())


def spectrum(x):
    # 256-point WiSig: 96 frequencies x 52 time steps, so VGG pools to 3x1.
    iq = torch.complex(x[:,0], x[:,1])
    win = torch.hann_window(32, device=x.device)
    stft = torch.stft(iq, 96, hop_length=5, win_length=32, window=win,
                      center=True, onesided=False, return_complex=True)
    return 10 * torch.fft.fftshift(stft, dim=1).abs().square().clamp_min(1e-10).log10()[:,None]


def cnn(layers):
    modules = []
    a = 1
    for b in layers:
        if b == 0:
            modules.append(nn.MaxPool2d(2))
        else:
            modules.extend([nn.Conv2d(a,b,3,padding=1,bias=False), nn.BatchNorm2d(b), nn.ReLU()])
            a = b
    return modules


def jr_models(n, device):
    rffp = nn.Sequential(*cnn([64,0,128,0,256,256,0,512,512,0,512,512,0]),
                         nn.Flatten(), nn.Linear(1536,1536), nn.ReLU(), nn.Linear(1536,n))
    sia = nn.Sequential(*cnn([32,0,64,0,64,0,64,0]), nn.Flatten(),
                        nn.Linear(1152,512), nn.ReLU(), nn.Linear(512,256), nn.ReLU(), nn.Linear(256,128))
    return rffp.to(device), sia.to(device)


def fit_jr(x, n, cfg, views, weight):
    rffp, sia = jr_models(n, x.device)
    opt = torch.optim.Adam(list(rffp.parameters())+list(sia.parameters()), lr=cfg['lr'])
    data = spectrum(x)
    extra = spectrum(views.flatten(0,1)).view(len(x),6,*data.shape[1:])
    exposure = torch.zeros(6,dtype=torch.long,device=x.device)
    db = data.view(n,5,*data.shape[1:]).mean(1)
    for step in range(1, cfg['steps']+1):
        idx = torch.randint(len(x), (cfg['batch'],), device=x.device)
        scene = torch.randint(6,(len(idx),),device=x.device)
        exposure.scatter_add_(0,scene,torch.ones_like(scene))
        y = (idx // 5).repeat(2)
        train = torch.cat([data[idx],extra[idx,scene]])
        logits = rffp(train)
        name = torch.where(torch.rand(len(y),device=x.device)<.5, logits.argmax(1),
                           torch.randint(n, y.shape, device=x.device))
        a, b = sia(torch.cat([train, db[name]])).chunk(2)
        d2 = (a-b).square().sum(1)
        con = torch.where(name == y, d2, F.relu(cfg['margin']-d2)).mean()
        ce = paired_loss(logits,y,weight)
        opt.zero_grad(set_to_none=True)
        (ce + con).backward()
        opt.step()
        if step % 100 == 0 or step == cfg['steps']:
            print("JRFFP-SC", n, step, float(ce.detach()), float(con.detach()), flush=True)
            if not torch.isfinite(ce + con):
                raise ValueError("Non-finite JRFFP-SC loss")
    rffp.eval()
    sia.eval()
    with torch.no_grad():
        # Paper leaves lambda open. Estimate it on known positive LOSO comparisons.
        loo = (5*db.repeat_interleave(5, dim=0) - data)/4
        tau = torch.quantile((encode(sia,data)-encode(sia,loo)).norm(dim=1), cfg['quantile'])
        return dict(rffp=rffp.state_dict(), sia=sia.state_dict(), db=db, tau=tau, sat_exposure=exposure.tolist())
