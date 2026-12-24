"""Standalone recovery by noise subtraction and a transferable complex equalizer."""
import torch
from torch import nn
from torch.nn import functional as F
from band_repair import rms
from iq_inverse import delay
from paired_front import evidence
from cycle_field import CycleBlock, WIDTH, PERIOD
from ramp_field import match
from panel import CROSS_EQUALIZER_ARMS as KEYS

# Share a channel realization during training only. No related input at inference.
CONFIG = dict(zip(KEYS,((False,False),(True,False),(False,True),(True,True)),strict=True))
FIELDS = ("total","noiseless","self","companion","restored","timing","clean",
          "teacher","amount","grad")


def group_keys(g):
    if g not in range(len(KEYS)):
        raise ValueError("Unknown equalizer fit")
    return KEYS[g:g+1]


def switch_pairs(x):
    if len(x)%2:
        raise ValueError("Expected equally sized paired halves")
    return x.roll(len(x)//2,dims=0)


def advance(x):
    # The aligned observation loses 24 samples at the end. Seed these positions
    # from two earlier repetitions; the local decoder handles their refinement.
    d = PERIOD[x.size(-1)]*2
    return torch.cat((x[:,24:],x[:,-d:24-d]),1)


def apply_filter(x,taps):
    # Zero-extended linear convolution. Tap lags are -4 through +12.
    n = x.size(1)
    kernel = F.pad(taps,(0,2*n-17)).roll(-4,dims=1)
    response = torch.fft.fft(kernel)
    return torch.fft.ifft(torch.fft.fft(x,n=2*n)*response)[:,:n]


def equalize(y,op,extend=advance):
    logits,taps,profile = op
    weight = logits.softmax(1)
    aligned = y+weight[:,2:3]*(extend(y)-y)
    inv = aligned+apply_filter(aligned,taps)
    a,b = profile.unbind(1)
    return inv+a*inv+b*inv.conj()


def unpack(x,channels):
    return x.reshape(len(x),channels,4,-1).transpose(2,3).reshape(len(x),channels,-1)


class Recovery(nn.Module):
    equalize = staticmethod(equalize)

    def __init__(self,key,n):
        super().__init__()
        self.key,self.n,self.period = key,n,PERIOD[n]
        self.transfer,self.guided = CONFIG[key]
        self.entry = nn.Conv1d(80,WIDTH,1)
        self.trunk = nn.ModuleList(CycleBlock(d) for d in (1,2,4,8))
        self.global_map = nn.Sequential(nn.GroupNorm(8,WIDTH),nn.SiLU(),
            nn.AdaptiveAvgPool1d(8),nn.Flatten(),nn.Linear(WIDTH*8,192),nn.SiLU(),
            nn.Linear(192,37))
        self.local_map = nn.Sequential(nn.AdaptiveAvgPool1d(16),nn.Conv1d(WIDTH,64,1),
                                       nn.SiLU(),nn.Conv1d(64,4,1))
        self.noise = nn.Sequential(nn.GroupNorm(8,WIDTH),nn.SiLU(),nn.Conv1d(WIDTH,12,1))
        self.write = nn.Conv1d(32,WIDTH,1)
        self.refine = nn.ModuleList(CycleBlock(d) for d in (1,4,2,1))
        self.output = nn.Sequential(nn.GroupNorm(8,WIDTH),nn.SiLU(),nn.Conv1d(WIDTH,12,1))
        for head in (self.global_map,self.local_map,self.noise,self.output):
            nn.init.normal_(head[-1].weight,std=.003)
            nn.init.zeros_(head[-1].bias)

    def recover(self,y):
        if y.ndim!=2 or y.size(1)!=self.n or y.dtype!=torch.complex64:
            raise ValueError("Expected native complex IQ")
        scale = rms(y)
        u = y/scale
        features,unit = evidence(u,self.period)
        h = self.entry(features)
        for layer in self.trunk:
            h = layer(h,self.period//4)
        params = self.global_map(h)
        logits = params[:,:3]
        taps = .16*torch.complex(params[:,3:20].tanh(),params[:,20:].tanh())
        profile = F.interpolate(self.local_map(h),size=self.n,mode="linear",align_corners=False)
        profile = torch.complex(profile[:,::2].tanh(),profile[:,1::2].tanh())
        profile = profile*profile.real.new_tensor([.4,.10])[None,:,None]
        op = (logits,taps,profile)

        re,im,level = unpack(self.noise(h),3).unbind(1)
        noise = unit*torch.complex(re,im)*(.25*level-2.2).sigmoid()
        received = u-noise
        z = self.equalize(received,op)
        basis = z/(z.abs()+.04)
        channels = torch.stack((z,received,delay(z,self.period),delay(z,-self.period)),1)
        values = torch.view_as_real(channels*basis[:,None].conj()).movedim(-1,2)
        local = self.write(values.reshape(len(y),8,-1,4).transpose(2,3).reshape(len(y),32,-1))
        for layer in self.refine:
            local = layer(local,self.period//4)
        a,b,c = unpack(self.output(local),3).unbind(1)
        residual = .12*torch.complex(a,b)*basis
        repair = z+residual*(.18/rms(residual)).clamp_max(1.)
        # Local fidelity can retain measured fine detail absent in the estimate.
        native = self.equalize(u,op)
        result = repair+(.5*c-1.).sigmoid()*(native-repair)
        weight = 1.-logits.softmax(1)[:,:1]
        out = y+weight*scale*(result/rms(result)-u)
        return out,received*scale,op

    def forward(self,y):
        return self.recover(y)[0]


@torch.no_grad()
def grouped(models,y):
    return {k:m(y) for k,m in models.items()}


def distance(value,x,anchor):
    normalized = value/rms(value)
    clean = x/rms(x)
    return (match(normalized,clean,anchor)-clean).abs().square().mean(1)


def objective(net,y,s,x,kind,reader,progress,*,penalty=None):
    output,denoised,op = net.recover(y)
    target = torch.where((kind==2)[:,None],advance(s),s)
    noisy = (kind!=0).float()
    def error(t):
        return (t*noisy).sum()/noisy.sum()
    e = distance(output,x,target)
    restored = error(e)
    self_wave = net.equalize(s/rms(s),op)
    own = error(distance(self_wave,x,target))
    other = error(distance(net.equalize(switch_pairs(s/rms(s)),op),switch_pairs(x),switch_pairs(target)))
    # Equal total coefficient in both arms. A donor provides only the operator.
    channel = .5*(own+other) if net.transfer else own
    var = (y-s).abs().square().mean(1)+.002*rms(y).flatten().square()
    denoise = ((denoised-s).abs().square().mean(1)/var.clamp_min(1.e-8)).mean()
    clean = ((output-y).abs().square().mean(1)*(1.-noisy)).sum()/(1.-noisy).sum()
    timing = F.cross_entropy(op[0],kind)
    guide = restored.new_zeros(())
    if net.guided:
        with torch.no_grad():
            teacher,tfeat = reader(x)
        pred,features = reader(output)
        kl = F.kl_div((pred/2).log_softmax(1),(teacher/2).softmax(1),reduction="none").sum(1)*4
        discrepancy = 1.-F.cosine_similarity(features.flatten(1),tfeat.flatten(1),dim=1)
        guide = ((kl+.6*discrepancy)*teacher.softmax(1).amax(1)).mean()
    loss = restored+.8*channel+.12*denoise+.20*timing+2.*clean+.08*min(1.,progress/.2)*guide
    change = (rms(output-y)/rms(y)).mean()
    extra = ()
    if penalty is not None:
        extra = (penalty(output,y,s,kind),)
        loss = loss+extra[0]
    return loss,torch.stack((loss,denoise,own,other,restored,timing,clean,guide,change,*extra)).detach()
