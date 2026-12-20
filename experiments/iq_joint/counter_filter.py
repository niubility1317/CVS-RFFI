"""Single-packet time-varying complex filters with independent source-only supervision."""
import copy
import torch
from torch import nn
from torch.nn import functional as F
from balanced_modes import Editor as Previous, Controller
from window_action import Recovery as SharedRecovery, rms, ARMS as INITIAL
from direct_paired import project
from panel import COUNTER_FILTER_ARMS as ARMS

RULES=("symmetric","protect","history","protect_history","physical_margin","physical_protect",
       "scale","scale_targets","filter","states","noise","joint","joint_protect",
       "joint_history","contribution","branches","interaction","open","redraw","verify")
N=len(RULES)
LAGS=(-24,-12,-4,-1,1,4,12,24)
DETAIL=(-4,-1,1,4)
TAPS=len(LAGS)+len(DETAIL)


def first(key):
    return ARMS[ARMS.index(key)//N*N]


def group(key):
    j=ARMS.index(first(key))
    return ARMS[j:j+N]


def origin(key):
    return "CPK"+str(8*(ARMS.index(key)//N))


def config(key):
    i=ARMS.index(key)%N
    return dict(rule=RULES[i],base="physical" if i in (4,5) else "symmetric",
                protect=i in (1,3,5) or i>=12,pair_memory=i in (2,3) or i>=13,
                adaptive=i>=6,filter_bank=i>=8,projected=8<=i<17,
                state_supervision=i in (7,9) or i>=11,
                noise_supervision=i in (7,10) or i>=11,
                contribution=i>=14,branch_protection=i>=15,interaction=i>=16,
                draws=4 if i>=18 else 2,transfer=i==19)


def lag(x,k):
    # A positive delay uses past samples. There is no circular edge connection.
    if k>0:
        return F.pad(x[:,:-k],(k,0))
    return F.pad(x[:,-k:],(0,-k))


def tap_basis(features):
    u,d=features[3][:,0],features[3][:,1]
    values=[lag(u,k)-u for k in LAGS]+[lag(d,k) for k in DETAIL]
    v=torch.stack(values,1)
    return v/(v.abs().square().mean(-1,True)+.01).sqrt()


def apply_taps(a,basis,coeff,projected):
    # Shared coefficients within short windows, linearly interpolated to sample rate.
    q=F.interpolate(coeff,size=a.shape[-1],mode="linear",align_corners=False)
    re,im=q.chunk(2,1)
    v=(basis*torch.complex(re,im)).sum(1)
    if projected:
        v=project(a,v[:,None])[:,0]
    # Smooth RMS saturation of this extra path only.
    return rms(a)*v/(1.+v.abs().square().mean(-1,True)/(.05**2)).sqrt()


class TemporalBlock(nn.Module):
    def __init__(self,dilation):
        super().__init__()
        self.fn=nn.Sequential(nn.GroupNorm(8,128),nn.Conv1d(128,128,3,padding=dilation,
                              dilation=dilation,groups=128),nn.Conv1d(128,256,1),nn.GLU(1),
                              nn.Conv1d(128,128,1))

    def forward(self,x):
        return x+.5*self.fn(x)


class Filter(nn.Module):
    def __init__(self):
        super().__init__()
        self.context=nn.Sequential(nn.LayerNorm(352),nn.Linear(352,128))
        self.local=nn.Sequential(nn.LayerNorm(60),nn.Linear(60,128))
        self.trunk=nn.Sequential(*(TemporalBlock(k) for k in (1,2,4,1)))
        self.status=nn.Linear(128,4)
        self.damage=nn.Conv1d(128,4,1)
        self.decode=nn.Sequential(nn.Conv1d(136,96,1),nn.SiLU())
        self.scale=nn.Conv1d(96,1,1)
        self.taps=nn.Conv1d(96,2*TAPS,1)
        for layer in (self.scale,self.taps):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self,features):
        ctx,local=features[:2]
        h=self.trunk((self.local(local)+self.context(ctx)[:,None]).transpose(1,2))
        status=self.status(h.mean(-1))
        damage=self.damage(h)
        cond=torch.cat((h,status.softmax(1)[:,:,None].expand_as(damage),damage.tanh()),1)
        z=self.decode(cond)
        scale=1.+self.scale(z).tanh()
        coeff=.012*self.taps(z).tanh() if self.taps is not None else None
        return status,damage,scale,coeff


class Editor(nn.Module):
    def __init__(self,i,original,adaptive):
        super().__init__()
        self.cfg=config(ARMS[i])
        self.original=copy.deepcopy(original)
        self.adaptive=copy.deepcopy(adaptive) if self.cfg["adaptive"] else None
        if self.adaptive is not None and not self.cfg["filter_bank"]:
            self.adaptive.taps=None

    def details(self,a,d,features):
        base,w,fresh,_,extra=self.original.details(a,d,features[:4])
        scale=a.real.new_ones((len(a),1,16))
        stats=damage=coeff=None
        filtered=torch.zeros_like(a)
        if self.adaptive is not None:
            stats,damage,scale,coeff=self.adaptive(features)
            if coeff is not None:
                filtered=apply_taps(a,features[4],coeff,self.cfg["projected"])
        gated=F.interpolate(scale,size=a.size(-1),mode="linear",align_corners=False)[:,0]*base
        change=gated+filtered
        return change,w,fresh+(gated-base)+filtered,filtered,stats,damage,scale,coeff,extra

    def forward(self,a,d,features):
        return self.details(a,d,features)[:3]


class Recovery(SharedRecovery):
    def __init__(self,key,n,source=None):
        super().__init__(INITIAL[8*(ARMS.index(key)//N)],n,source)
        self.key=key
        soft,direct=Controller(False),Controller(True)
        standard=Previous(self.heads[5],soft,direct,1)
        physical=Previous(self.heads[5],soft,direct,15)
        adaptive=Filter()
        self.heads=nn.ModuleList([Editor(i,physical if i in (4,5) else standard,adaptive) for i in range(N)])

    @torch.no_grad()
    def inputs(self,y,a):
        d,features=super().inputs(y,a)
        return d,(*features,tap_basis(features))

    @torch.no_grad()
    def forward(self,y):
        a=self.parent(y)
        d,x=self.inputs(y,a)
        return a+self.heads[ARMS.index(self.key)%N](a,d,x)[0]


def select(key,weights):
    return torch.full((len(weights),),ARMS.index(key)%N+1,device=weights.device,dtype=torch.long)


def choose(key,a,waves,weights):
    return waves[:,ARMS.index(key)%N],select(key,weights)[:,None].float()
