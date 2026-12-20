"""Per-action utility and veto learned from a single received IQ packet."""
import copy
import torch
from torch import nn
from torch.nn import functional as F
import action_control as old
from disagreement import synthesize
from panel import VALUE_FIT_ARMS as ARMS

RULES=("coarse_fit","coarse_rank","coarse_both","coarse_joint",
       "fine_fit","fine_rank","fine_both","fine_joint","time","frequency",
       "veto","joint_veto","frozen_veto","branches","reverse","local_noise",
       "extra","extra_joint","long_both","long_noise")
N=len(RULES)


def first(key):
    return ARMS[ARMS.index(key)//N*N]


def group(key):
    j=ARMS.index(first(key))
    return ARMS[j:j+N]


def origin(key):
    return "AXC"+str(ARMS.index(key)//N*N+7)


def config(key):
    i=ARMS.index(key)%N
    return dict(rule=RULES[i],time_detail=i>=4 and i!=9,freq_detail=i>=4 and i!=8,
                regress=i not in (1,5),rank=i not in (0,4),veto=10<=i<=17 or i==19,
                branch_target=13<=i<=17 or i==19,reverse=14<=i<=17 or i==19,
                noise_target=15<=i<=17 or i==19,residual=i in (16,17),
                value_wave=i in (3,7,11,12,17),veto_wave=i==11,draws=8 if i>=18 else 4)


def detail(f,a,parts,*,time=True,freq=True):
    """Three candidate corrections. Pool inside each of the 16 windows."""
    p,d=parts
    shifts=torch.stack((p,d,p+d),1)/old.rms(a)[:,None]
    u,x=f[3][:,0:1],f[3][:,1:2]

    def compress(u,x,z):
        def inner(v):
            t=z*v.conj()/(z.abs()*v.abs()+1.e-6)
            return t.real,t.imag
        feat=torch.stack((u.abs().expand_as(z.real),x.abs().expand_as(z.real),
                          (100*z.abs()).log1p(),(100*z.real).asinh(),(100*z.imag).asinh(),
                          *inner(u),*inner(x)),2)
        return F.adaptive_avg_pool1d(feat.flatten(0,1),256).view(len(a),3,9,256)

    def spectrum(v):
        return torch.fft.fft(v.reshape(len(a),v.size(1),16,-1),norm="ortho").flatten(2)
    return (compress(u,x,shifts) if time else None,
            compress(spectrum(u),spectrum(x),spectrum(shifts)) if freq else None)


def correction(prior,score,veto=None):
    if veto is not None:
        score=score-.15*veto
    return (prior.clamp_min(1.e-8).log()+F.pad(score,(1,0))/.12).softmax(1)


class Value(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode=old.Encoder(68)
        self.high=nn.Sequential(nn.Conv1d(18,48,7,4,3),nn.SiLU(),
                                nn.Conv1d(48,64,5,4,2),nn.SiLU())
        self.kind=nn.Parameter(torch.randn(3,16)*.1)
        self.merge=nn.Sequential(nn.Conv1d(208,96,1),nn.SiLU(),
                                 nn.Conv1d(96,64,3,padding=1),nn.SiLU())
        self.value=nn.Linear(64,1)
        self.risk=nn.Sequential(nn.Linear(64,32),nn.SiLU(),nn.Linear(32,1))
        self.branches=nn.Linear(64,4)
        self.local=nn.Conv1d(128,4,1)
        self.extra=nn.Sequential(nn.Conv1d(128,64,3,padding=1),nn.SiLU(),nn.Conv1d(64,6,1))
        nn.init.zeros_(self.extra[-1].weight)
        nn.init.zeros_(self.extra[-1].bias)

    def specialize(self,i):
        self.cfg=cfg=config(ARMS[i])
        if not cfg["time_detail"] and not cfg["freq_detail"]:
            self.high=None
        for name,flag in (("risk","veto"),("branches","branch_target"),
                          ("local","noise_target"),("extra","residual")):
            if not cfg[flag]:
                setattr(self,name,None)
        return self

    def estimate(self,a,f,observations):
        extra,prior,time,freq=observations
        h=self.encode(f,extra)
        common=h[:,None].expand(-1,3,-1,-1).flatten(0,1)
        if self.high is None:
            fine=h.new_zeros((len(a)*3,64,16))
        else:
            if not self.cfg["time_detail"]:
                time=torch.zeros_like(freq)
            if not self.cfg["freq_detail"]:
                freq=torch.zeros_like(time)
            fine=self.high(torch.cat((time,freq),2).flatten(0,1))
        kind=self.kind[None,:,:,None].expand(len(a),-1,-1,16).flatten(0,1)
        z=self.merge(torch.cat((common,fine,kind),1)).mean(2).view(len(a),3,64)
        score=self.value(z).squeeze(-1).tanh()
        risk=None if self.risk is None else self.risk(z.detach()).squeeze(-1)
        branch=None if self.branches is None else self.branches(z).tanh()
        local=None if self.local is None else self.local(h)
        # Only the separate residual predictor sees the correction gradient in Q.
        delta=(0. if self.extra is None else
               synthesize(a,f[4],.004*self.extra(h.detach()).tanh()))
        return score,risk,branch,local,delta

    def forward(self,a,f,parts,observations):
        score,risk,_,_,delta=self.estimate(a,f,observations)
        w=correction(observations[1],score,None if risk is None else risk.sigmoid())
        return old.mix(parts,w)+delta,w


class Recovery(old.Recovery):
    def __init__(self,key,n,source=None):
        nn.Module.__init__(self)
        self.key=key
        prev=old.Recovery(origin(key),n) if source is None else source
        self.parent,self.field,self.bank,self.anchor=prev.parent,prev.field,prev.bank,prev.heads[7]
        self.eval().requires_grad_(False)
        template=Value()
        self.heads=nn.ModuleList([copy.deepcopy(template).specialize(i) for i in range(N)])

    @torch.no_grad()
    def observe(self,a,d,f,cfg=None):
        parts=self.bank(a,d,f)
        prior=self.anchor.predict(a,f,parts)[0]
        details=detail(f,a,parts,time=cfg is None or cfg["time_detail"],
                       freq=cfg is None or cfg["freq_detail"])
        return parts,(old.action_features(a,parts),prior,*details)

    @torch.no_grad()
    def proposals(self,y):
        a=self.parent(y)
        d,f=self.inputs(y,a)
        parts,obs=self.observe(a,d,f)
        out=[head(a,f,parts,obs) for head in self.heads]
        return a,torch.stack([a+v[0] for v in out],1),torch.stack([v[1] for v in out],1)

    @torch.no_grad()
    def forward(self,y):
        a=self.parent(y)
        d,f=self.inputs(y,a)
        head=self.heads[ARMS.index(self.key)%N]
        parts,obs=self.observe(a,d,f,head.cfg)
        return a+head(a,f,parts,obs)[0]


def select(key,weights):
    return torch.full((len(weights),),ARMS.index(key)%N+1,device=weights.device,dtype=torch.long)


def choose(key,a,waves,weights):
    return waves[:,ARMS.index(key)%N],select(key,weights)[:,None].float()
