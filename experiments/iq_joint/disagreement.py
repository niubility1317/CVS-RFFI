"""Single-IQ conditional disagreement estimation and selective raw-detail synthesis."""
import copy
import torch
from torch import nn
from torch.nn import functional as F
from balanced_modes import Editor as Physical, Controller
from counter_filter import TemporalBlock
from direct_paired import project
from window_action import Recovery as SharedRecovery, rms, ARMS as INITIAL
from panel import DISAGREEMENT_ARMS as ARMS

RULES=("physical","protected","four","four_equal","conditional","conditional_equal",
       "soft_trust","noise_rank","local","simulator","direction","raw","ablate_raw",
       "direction_raw","noise_target","branch","four_noise","veto","imitate","both")
N=len(RULES)
LIMIT=.018


def first(key):
    return ARMS[ARMS.index(key)//N*N]


def group(key):
    j=ARMS.index(first(key))
    return ARMS[j:j+N]


def origin(key):
    return "CPK"+str(8*(ARMS.index(key)//N))


def config(key):
    i=ARMS.index(key)%N
    return dict(rule=RULES[i],adaptive=i>=2,conditional=i>=4,balanced=i==3 or i>=5,
                protect=i==1,soft_trust=i>=6,noise_rank=i>=7,local_detail=i>=8,
                simulator_targets=i>=9,directional=i==10 or i>=13,reinjection=i>=11,
                raw_contribution=i>=12,noise_target=i>=14,branch_protection=i>=15,
                draws=4 if i>=16 else 2,transfer=("none" if i<17 else RULES[i]))


def factorized_log_prob(logits):
    # Status order is both wrong, raw only, PDV4 only, both right.
    disagree,raw,both=logits.unbind(-1)
    no,yes=F.logsigmoid(-disagree),F.logsigmoid(disagree)
    return torch.stack((no+F.logsigmoid(-both),yes+F.logsigmoid(raw),
                        yes+F.logsigmoid(-raw),no+F.logsigmoid(both)),-1)


def detail_basis(a,features):
    # The residual is the observed raw packet tied in delay, scale and phase to PDV4.
    v=features[3][:,1]
    def smooth(width):
        def avg(z):
            return F.avg_pool1d(z[:,None],width,1,width//2,count_include_pad=False)[:,0]
        return torch.complex(avg(v.real),avg(v.imag))
    short,long=smooth(9),smooth(65)
    bands=project(a,torch.stack((long,short-long,v-short),1))
    return bands/(bands.abs().square().mean(-1,True)+.01).sqrt()


def synthesize(a,bands,coeff):
    re,im=F.interpolate(coeff,size=a.size(-1),mode="linear",align_corners=False).chunk(2,1)
    v=(torch.complex(re,im)*bands).sum(1)
    return rms(a)*project(a,v[:,None])[:,0]


class Evidence(nn.Module):
    def __init__(self):
        super().__init__()
        self.context=nn.Sequential(nn.LayerNorm(352),nn.Linear(352,128))
        self.local=nn.Sequential(nn.LayerNorm(60),nn.Linear(60,128))
        self.trunk=nn.Sequential(*(TemporalBlock(k) for k in (1,2,4,1)))
        self.flat=nn.Linear(128,4)
        self.tree=nn.Linear(128,3)
        self.damage=nn.Conv1d(128,4,1)
        self.decode=nn.Sequential(nn.Conv1d(136,96,1),nn.SiLU())
        self.scale=nn.Conv1d(96,1,1)
        self.coeff=nn.Conv1d(96,6,1)
        self.front=nn.Sequential(nn.Conv1d(16,32,7,stride=2,padding=3),nn.SiLU(),
                    nn.Conv1d(32,64,5,stride=2,padding=2,groups=8),nn.SiLU(),
                    nn.Conv1d(64,128,1),nn.AdaptiveAvgPool1d(16))
        for layer in (self.scale,self.coeff):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def configure(self,cfg):
        if cfg["conditional"]:
            self.flat=None
        else:
            self.tree=None
        if not cfg["local_detail"]:
            self.front=None
        if not cfg["reinjection"]:
            self.coeff=None

    def forward(self,features):
        ctx,local,signals=features[:3]
        x=(self.local(local)+self.context(ctx)[:,None]).transpose(1,2)
        if self.front is not None:
            x=x+self.front(signals)
        h=self.trunk(x)
        z=h.mean(-1)
        logp=(factorized_log_prob(self.tree(z)) if self.tree is not None
              else self.flat(z).log_softmax(-1))
        damage=self.damage(h)
        condition=torch.cat((h,logp.exp()[:,:,None].expand_as(damage),damage.tanh()),1)
        dec=self.decode(condition)
        scale=1.+self.scale(dec).tanh()
        coeff=None if self.coeff is None else LIMIT*self.coeff(dec).tanh()
        return logp,damage,scale,coeff


class Editor(nn.Module):
    def __init__(self,i,original,adaptive):
        super().__init__()
        self.cfg=config(ARMS[i])
        self.original=copy.deepcopy(original)
        self.adaptive=None
        if self.cfg["adaptive"]:
            self.adaptive=copy.deepcopy(adaptive)
            self.adaptive.configure(self.cfg)

    def details(self,a,d,features):
        base,w,fresh,_,physical=self.original.details(a,d,features[:4])
        scale=a.real.new_ones((len(a),1,16))
        logits=damage=coeff=None
        injected=torch.zeros_like(a)
        if self.adaptive is not None:
            logits,damage,scale,coeff=self.adaptive(features)
            if coeff is not None:
                injected=synthesize(a,features[4],coeff)
        mult=F.interpolate(scale,size=a.size(-1),mode="linear",align_corners=False)[:,0]
        change=base*mult+injected
        return change,w,fresh+base*(mult-1)+injected,injected,logits,damage,scale,coeff,physical*mult

    def forward(self,a,d,features):
        return self.details(a,d,features)[:3]


class Recovery(SharedRecovery):
    def __init__(self,key,n,source=None):
        super().__init__(INITIAL[8*(ARMS.index(key)//N)],n,source)
        self.key=key
        original=Physical(self.heads[5],Controller(False),Controller(True),15)
        adaptive=Evidence()
        self.heads=nn.ModuleList([Editor(i,original,adaptive) for i in range(N)])

    @torch.no_grad()
    def inputs(self,y,a):
        d,features=super().inputs(y,a)
        return d,(*features,detail_basis(a,features))

    @torch.no_grad()
    def forward(self,y):
        a=self.parent(y)
        d,x=self.inputs(y,a)
        return a+self.heads[ARMS.index(self.key)%N](a,d,x)[0]


def select(key,weights):
    return torch.full((len(weights),),ARMS.index(key)%N+1,device=weights.device,dtype=torch.long)


def choose(key,a,waves,weights):
    return waves[:,ARMS.index(key)%N],select(key,weights)[:,None].float()
