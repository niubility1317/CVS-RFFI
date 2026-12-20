"""Independent single-IQ waveform editors with class-balanced training controls."""
import copy
import torch
from torch import nn
from conditional_residual import Correction
from window_action import Recovery as SharedRecovery, rms, gain_edit, ARMS as INITIAL
from panel import BALANCED_MODES_ARMS as ARMS

RULES=("mean","symmetric","dual","exempt","omit_seq","boundary","seq","center_grad",
       "global_balanced","quarter","adaptive","adaptive_balanced","direct","direct_balanced",
       "direct_wave","direct_identity","fixed_balanced","fixed_direct","four_draws","verify_transfer")
N=len(RULES)


def first(key):
    return ARMS[ARMS.index(key)//N*N]


def group(key):
    j=ARMS.index(first(key))
    return ARMS[j:j+N]


def origin(key):
    return "CPK"+str(8*(ARMS.index(key)//N))


def config(key):
    i=ARMS.index(key)%N
    balance={0:"mean",1:"symmetric",3:"exempt",7:"center_grad",9:"none",10:"none",12:"none"}.get(i,"dual")
    physical=("none" if i<9 or i==16 else "quarter" if i==9 else "adaptive" if i in (10,11) else "direct")
    layer={4:4,5:11,6:0}.get(i,8) if i<8 else None
    return dict(rule=RULES[i],balance=balance,physical=physical,layer=layer,
                fixed_half=i>=16,draws=4 if i>=18 else 2,transfer=i==19,
                physical_target={14:"wave",15:"margin",19:"peer"}.get(i,"none"))


def raw_basis(a):
    # Whole-packet complex directions. Normalize each direction separately in the
    # coordinates of the current observation, never across a minibatch.
    scale=rms(a)
    u=a/scale
    t=torch.linspace(-1.,1.,a.shape[-1],device=a.device,dtype=a.real.dtype)
    modes=torch.stack((u,u.conj(),u*(u.abs().square()-1.),u*t),1)
    return modes


def mode_basis(a):
    modes=raw_basis(a)
    return modes/(modes.abs().square().mean(-1,True)+1.e-6).sqrt()*rms(a)[:,None]


def split_modes(a,v):
    # Joint least squares handles correlated image/cubic modes.
    basis=raw_basis(a)
    basis=basis/(basis.abs().square().sum(-1,True)+1.e-6).sqrt()
    gram=basis.conj()@basis.transpose(1,2)
    rhs=basis.conj()@v[:,:,None]
    coeff=torch.linalg.solve(gram+1.e-4*torch.eye(4,device=a.device,dtype=a.dtype),rhs)
    return coeff*basis


class Controller(nn.Module):
    def __init__(self,direct):
        super().__init__()
        self.direct=direct
        self.map=nn.Sequential(nn.LayerNorm(472),nn.Linear(472,64),nn.SiLU(),
                               nn.Linear(64,8 if direct else 4))
        nn.init.zeros_(self.map[-1].weight)
        nn.init.constant_(self.map[-1].bias,0. if direct else -1.0986122886681098)

    def forward(self,features):
        context,local=features[:2]
        v=self.map(torch.cat((context,local.mean(1),local.std(1,unbiased=False)),1))
        if self.direct:
            re,im=v.chunk(2,1)
            return .01*torch.complex(re.tanh(),im.tanh())
        return torch.sigmoid(v)


class Editor(Correction):
    def __init__(self,template,soft,direct,i):
        super().__init__(template,3 if i>=16 else 0 if i<8 else 1)
        self.mode=config(ARMS[i])["physical"]
        self.control=copy.deepcopy(soft if self.mode=="adaptive" else direct) if self.mode in ("adaptive","direct") else None

    def details(self,a,d,features):
        coeff=a.new_zeros((len(a),4))
        extra=torch.zeros_like(a)
        if self.mode in ("quarter","adaptive"):
            base,w,_=self.gains(a,d,features)
            re,im=self.extra(features[2]).chunk(2,1)
            v=(torch.complex(re,im)*features[3]).sum(1)*(.01*rms(a))
            rates=self.control(features) if self.control is not None else a.real.new_full((len(a),4),.25)
            modes=split_modes(a,v)
            extra=(rates[:,:,None]*modes).sum(1)
            coeff=rates.to(a.dtype)
            fresh=v-modes.sum(1)
            change=base+fresh
        else:
            change,w,fresh=super().forward(a,d,features)
            if self.mode=="direct":
                coeff=self.control(features)
                extra=(mode_basis(a)*coeff[:,:,None]).sum(1)
        return change+extra,w,fresh+extra,coeff,extra

    def forward(self,a,d,features):
        return self.details(a,d,features)[:3]


class Recovery(SharedRecovery):
    def __init__(self,key,n,source=None):
        super().__init__(INITIAL[8*(ARMS.index(key)//N)],n,source)
        self.key=key
        soft=Controller(False)
        direct=Controller(True)
        self.heads=nn.ModuleList([Editor(self.heads[5],soft,direct,i) for i in range(N)])

    @torch.no_grad()
    def forward(self,y):
        a=self.parent(y)
        d,x=self.inputs(y,a)
        return a+self.heads[ARMS.index(self.key)%N](a,d,x)[0]


def select(key,weights):
    return torch.full((len(weights),),ARMS.index(key)%N+1,device=weights.device,dtype=torch.long)


def choose(key,a,waves,weights):
    return waves[:,ARMS.index(key)%N],select(key,weights)[:,None].float()
