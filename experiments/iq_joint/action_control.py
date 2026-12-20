"""Explicit control of single-IQ actions. No readout, clean target or peer at inference."""
import copy
import torch
from torch import nn
from torch.nn import functional as F
from balanced_modes import Controller,Editor as Physical
from counter_filter import TemporalBlock
from disagreement import Editor as Initial,detail_basis,factorized_log_prob,synthesize,LIMIT
from window_action import Recovery as SharedRecovery, rms, ARMS as INITIAL
from panel import ACTION_CONTROL_ARMS as ARMS

RULES=("physical","detail","sum","half","free","aux","state","hybrid","value_aux",
       "direct","value","risk","opposite","repeat_harm","simulator","protect",
       "update_detail","update_physical","update_both","update_misses")
N=len(RULES)
FIXED=((0.,1.,0.,0.),(0.,0.,1.,0.),(0.,0.,0.,1.),(0.,.5,.5,0.))


def first(key):
    return ARMS[ARMS.index(key)//N*N]


def group(key):
    j=ARMS.index(first(key))
    return ARMS[j:j+N]


def origin(key):
    return "CPK"+str(8*(ARMS.index(key)//N))


def config(key):
    i=ARMS.index(key)%N
    route=("fixed" if i<4 else "free" if i<=5 else "state" if i==6 else
           "hybrid" if i<=8 else "value" if i==10 else "direct")
    return dict(rule=RULES[i],route=route,controller=i>=4,state_target=i>=5,value_target=i>=8,
                harm_cost=2. if i==11 else 1.,rank_opposite=i>=12,repeat_harm=i>=13,
                simulator_targets=i>=14,branch_protection=i>=15,revise_detail=i in (16,18,19),
                revise_physical=i>=17,misses_only=i==19,draws=4)


def action_weights(mode,free,logp,values,harm_cost):
    # State order: both wrong, raw only, anchor only, both right.
    # Action order: keep, physical, detail, joint.
    mapped=logp.exp()[:,[2,3,1,0]]
    if mode=="free":
        return free.softmax(1)
    if mode=="state":
        return mapped
    hybrid=.5*(free.softmax(1)+mapped)
    if mode=="hybrid":
        return hybrid
    benefit,harm=values.unbind(-1)
    score=F.pad(benefit-harm_cost*harm,(1,0))/.12
    if mode=="value":
        return score.softmax(1)
    if mode!="direct":
        raise ValueError("Unknown action mapping")
    return (hybrid.clamp_min(1.e-8).log()+score).softmax(1)


def mix(parts,weights):
    p,d=parts
    return p*(weights[:,1:2]+weights[:,3:4])+d*(weights[:,2:3]+weights[:,3:4])


def action_features(a,parts):
    p,d=parts
    # Measurements are per packet. Control loss cannot modify a generator by
    # manipulating its statistics instead of the actual synthesized waveform.
    def tiles(x):
        return (x/rms(a)).reshape(len(a),16,-1)
    u,p,d=tiles(a),tiles(p.detach()),tiles(d.detach())
    def power(x):
        return x.abs().square().mean(2)
    def overlap(x,y):
        v=(x*y.conj()).mean(2)/(power(x)*power(y)+1.e-12).sqrt()
        return v.real,v.imag
    return torch.stack((torch.log1p(power(100*p)),torch.log1p(power(100*d)),
                        *overlap(u,p),*overlap(u,d),*overlap(p,d)),2)


class Encoder(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.global_code=nn.Sequential(nn.LayerNorm(352),nn.Linear(352,128))
        self.local=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,128))
        self.front=nn.Sequential(nn.Conv1d(16,32,7,stride=2,padding=3),nn.SiLU(),
                                 nn.Conv1d(32,64,5,stride=2,padding=2,groups=8),nn.SiLU(),
                                 nn.Conv1d(64,128,1),nn.AdaptiveAvgPool1d(16))
        self.blocks=nn.Sequential(*(TemporalBlock(k) for k in (1,2,4,1)))

    def forward(self,f,extra=None):
        local=f[1] if extra is None else torch.cat((f[1],extra),2)
        h=(self.global_code(f[0])[:,None]+self.local(local)).transpose(1,2)
        return self.blocks(h+self.front(f[2]))


class Detail(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode=Encoder(60)
        self.coeff=nn.Conv1d(128,6,1)
        nn.init.zeros_(self.coeff.weight)
        nn.init.zeros_(self.coeff.bias)

    def forward(self,a,f):
        coeff=LIMIT*self.coeff(self.encode(f)).tanh()
        return synthesize(a,f[4],coeff),coeff


class Bank(nn.Module):
    def __init__(self,template):
        super().__init__()
        original=Physical(template,Controller(False),Controller(True),15)
        self.physical=Initial(0,original,None)
        self.detail=Detail()

    def forward(self,a,d,f):
        return self.physical(a,d,f)[0],self.detail(a,f)[0]


class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode=Encoder(68)
        self.free=nn.Linear(128,4)
        self.tree=nn.Linear(128,3)
        self.outcomes=nn.Linear(128,6)
        self.damage=nn.Conv1d(128,4,1)
        nn.init.zeros_(self.outcomes.weight)
        nn.init.constant_(self.outcomes.bias,-2.)

    def forward(self,f,extra):
        h=self.encode(f,extra)
        z=h.mean(2)
        return (self.free(z),factorized_log_prob(self.tree(z)),
                self.outcomes(z).view(len(z),3,2).sigmoid(),self.damage(h))


class Readout(nn.Module):
    def __init__(self,i,bank,policy):
        super().__init__()
        self.cfg=config(ARMS[i])
        self.i=i
        self.policy=copy.deepcopy(policy) if self.cfg["controller"] else None
        self.physical=copy.deepcopy(bank.physical) if self.cfg["revise_physical"] else None
        self.detail=copy.deepcopy(bank.detail) if self.cfg["revise_detail"] else None

    def copy_from(self,bank):
        if self.physical is not None:
            self.physical.load_state_dict(bank.physical.state_dict())
        if self.detail is not None:
            self.detail.load_state_dict(bank.detail.state_dict())

    def actions(self,a,d,f,shared):
        p=shared[0] if self.physical is None else self.physical(a,d,f)[0]
        v=shared[1] if self.detail is None else self.detail(a,f)[0]
        return p,v

    def predict(self,a,f,parts):
        if self.policy is None:
            return a.real.new_tensor(FIXED[self.i]).expand(len(a),4),None
        values=self.policy(f,action_features(a,parts))
        free,logp,benefit,_=values
        w=action_weights(self.cfg["route"],free,logp,benefit,self.cfg["harm_cost"])
        return w,values

    def forward(self,a,d,f,shared):
        parts=self.actions(a,d,f,shared)
        w,_=self.predict(a,f,parts)
        return mix(parts,w),w


class Recovery(SharedRecovery):
    def __init__(self,key,n,source=None):
        super().__init__(INITIAL[8*(ARMS.index(key)//N)],n,source)
        self.key=key
        self.bank=Bank(self.heads[5])
        policy=Policy()
        self.heads=nn.ModuleList([Readout(i,self.bank,policy) for i in range(N)])

    @torch.no_grad()
    def inputs(self,y,a):
        d,f=super().inputs(y,a)
        return d,(*f,detail_basis(a,f))

    @torch.no_grad()
    def proposals(self,y):
        a=self.parent(y)
        d,f=self.inputs(y,a)
        shared=self.bank(a,d,f)
        out=[head(a,d,f,shared) for head in self.heads]
        return a,torch.stack([a+v[0] for v in out],1),torch.stack([v[1] for v in out],1)

    @torch.no_grad()
    def forward(self,y):
        a=self.parent(y)
        d,f=self.inputs(y,a)
        head=self.heads[ARMS.index(self.key)%N]
        p=self.bank.physical(a,d,f)[0] if head.physical is None else None
        raw=self.bank.detail(a,f)[0] if head.detail is None else None
        return a+head(a,d,f,(p,raw))[0]


def select(key,weights):
    return torch.full((len(weights),),ARMS.index(key)%N+1,device=weights.device,dtype=torch.long)


def choose(key,a,waves,weights):
    return waves[:,ARMS.index(key)%N],select(key,weights)[:,None].float()
