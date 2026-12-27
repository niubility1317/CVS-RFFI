"""Dense phase-equivariant cycle residuals. All operations are packet-local."""
import torch
from torch import nn
from torch.nn import functional as F
from iq_inverse import delay
from band_repair import rms, align
from panel import CYCLE_FIELD_ARMS as KEYS

PARENT = "BTL1"
PERIOD = {256:20,8192:1024}
STRENGTH = (.25,.5,.75,1.)
PLANS = tuple((guided,gain) for guided in (False,True) for gain in STRENGTH)
CONFIG = dict(zip(KEYS,PLANS,strict=True))
WIDTH = 96
FIELDS = ("loss","wave","twin","clean","shape","soft","protect","feature","step_rms","grad")


def group_keys(g):
    if g not in (0,1):
        raise ValueError("Invalid training group")
    return KEYS[4*g:4*g+4]


def parts(backbone,y):
    taps = backbone.prefix(y)
    z = backbone.finish(y,taps)[0]
    return y,taps["base"],taps["tc"],taps[backbone.cut],z


class CycleBlock(nn.Module):
    def __init__(self,dilation):
        super().__init__()
        self.norm = nn.GroupNorm(8,WIDTH)
        self.local = nn.Conv1d(WIDTH,WIDTH,5,padding=2*dilation,dilation=dilation,groups=WIDTH)
        self.pool = nn.Sequential(nn.Conv1d(2*WIDTH,WIDTH,1),nn.SiLU(),nn.Conv1d(WIDTH,2*WIDTH,1))
        self.mix = nn.Conv1d(WIDTH,WIDTH,1)

    def aggregate(self,h,period):
        n = h.shape[-1]
        # Periodic positions are pooled only over real samples of this burst.
        a = F.pad(h,(0,(-n)%period)).reshape(len(h),WIDTH,-1,period)
        count = (n//period)+(torch.arange(period,device=h.device)<n%period).to(h.dtype)
        return (a.sum(2)/count).repeat(1,1,a.size(2))[...,:n]

    def forward(self,x,period):
        h = self.norm(x)
        mu = self.aggregate(h,period)
        step,gate = self.pool(torch.cat((self.local(h),mu),1)).chunk(2,1)
        return x+self.mix(step*gate.sigmoid())


class Field(nn.Module):
    def __init__(self,n,block=CycleBlock):
        super().__init__()
        self.period = PERIOD[n]
        self.input = nn.Conv1d(20*4,WIDTH,1)
        self.blocks = nn.ModuleList(block(d) for d in (1,2,4,8,2,1))
        self.head = nn.Sequential(nn.GroupNorm(8,WIDTH),nn.SiLU(),nn.Conv1d(WIDTH,4*4,1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self,data):
        y,obs,tc,anchor,z = data
        scale = rms(z)
        u = z/scale
        raw = y/rms(y)
        carrier = u/(u.abs()+.04)
        # Represent local detail in the phase frame of z. A global IQ rotation
        # changes the carrier by exactly the same phase as every input.
        stack = torch.stack((u,align(raw,u),align(delay(raw,-24),u),
            (obs-z)/scale, (tc-obs)/scale, (anchor-tc)/scale, (z-anchor)/scale,
            delay(u,self.period),delay(u,-self.period),delay(u,1)-delay(u,-1)),1)
        h = torch.view_as_real(stack*carrier[:,None].conj()).movedim(-1,2)
        h = self.input(h.reshape(len(z),20,-1,4).transpose(2,3).reshape(len(z),80,-1))
        for block in self.blocks:
            h = block(h,self.period//4)
        logits = self.head(h).reshape(len(z),4,4,-1).transpose(2,3).reshape(len(z),4,-1)
        # Two independent waveform components: carrier amplitude/phase and local innovation.
        c = torch.complex(logits[:,0],logits[:,1])
        e = torch.complex(logits[:,2],logits[:,3])
        innovation = u-.5*(delay(u,1)+delay(u,-1))
        delta = .06*(c*carrier+e*innovation)
        delta = delta-u*(delta*u.conj()).mean(1,keepdim=True)
        return scale*delta*(.12/rms(delta)).clamp_max(1.)


class Recovery(nn.Module):
    def __init__(self,key,backbone,n):
        super().__init__()
        self.key,self.backbone,self.n = key,backbone,n
        self.guided,self.strength = CONFIG[key]
        self.field = Field(n)

    def recover(self,data):
        return data[-1]+self.strength*self.field(data)

    def forward(self,y):
        if y.ndim!=2 or y.size(1)!=self.n or y.dtype!=torch.complex64:
            raise ValueError("Expected native single-packet IQ")
        return self.recover(parts(self.backbone,y))


@torch.no_grad()
def grouped(models,y):
    net = next(iter(models.values()))
    if any(k!=m.key or m.guided!=net.guided for k,m in models.items()):
        raise ValueError("Mismatched fit")
    data = parts(net.backbone,y)
    delta = net.field(data)
    return {k:data[-1]+m.strength*delta for k,m in models.items()}


def objective(net,data,clean,clean_scores,anchor_scores,reader,progress,*,carrier_fit=None,pair_route=None,dual=None):
    z = data[-1]
    x = clean/rms(clean)
    output = net.recover(data)
    u = output/rms(output)
    matched = align(u,x) if carrier_fit is None else carrier_fit(u,x,z)
    diff = (matched-x).abs().square().mean(1)
    wave = diff.mean()
    keep = diff[-4:].mean()
    a,b = matched[:-4].chunk(2)
    if pair_route is not None:
        a,b = pair_route(a,b,clean_scores[:-4],anchor_scores[:-4])
    twin = (a-b).abs().square().mean()
    def spectrum(t):
        return (torch.fft.fft(t,norm="ortho").abs()+.03).log()
    shape = F.smooth_l1_loss(spectrum(u if carrier_fit is None else matched),spectrum(x),beta=.2)
    step = rms(output-z)/rms(z)
    loss = wave+.35*twin+.60*keep+.08*shape+.05*step.square().mean()
    if dual is not None:
        guided,metrics = dual(output,z,clean,clean_scores,anchor_scores)
        loss = loss+min(1.,progress/.20)*guided
        return loss,torch.cat((torch.stack((loss,wave,twin,keep,shape,step.mean())),metrics)).detach()
    soft = protect = feature = loss.new_zeros(())
    if net.guided:
        scores,h = reader(output)
        with torch.no_grad():
            _,h0 = reader(clean)
            confidence,label = clean_scores.softmax(1).max(1)
            trust = confidence.square()
            other = F.one_hot(label,num_classes=scores.size(1)).bool()
        def margin(t):
            return t.gather(1,label[:,None]).flatten()-t.masked_fill(other,-torch.inf).amax(1)
        old,new = margin(anchor_scores),margin(scores)
        soft = (trust*F.kl_div((scores/2).log_softmax(1),(clean_scores/2).softmax(1),
                                reduction="none").sum(1)*4).mean()
        protect = (trust*F.softplus(old.clamp(.75,2.)-new)).mean()
        feature = (1-F.cosine_similarity(h.flatten(1),h0.flatten(1),dim=1)).mean()
        loss = loss+min(1.,progress/.20)*(.035*soft+.060*protect+.12*feature)
    return loss,torch.stack((loss,wave,twin,keep,shape,soft,protect,feature,step.mean())).detach()
