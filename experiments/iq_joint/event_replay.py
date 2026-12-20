"""Score measured restoration paths, using a single received IQ packet."""
import copy
import torch
from torch import nn
from torch.nn import functional as F
import action_control as old
from panel import EVENT_REPLAY_ARMS as ARMS

RULES=("local_direct","local_pair","local_event","wide_direct","wide_pair","uniform",
       "event","opposite","simulator","t1","t2","time","freq","pa","response","joint",
       "all_features","selective","long_event","long_selective")
N=len(RULES)
# Coefficients of the inherited correction and the phase/delay-aligned return.
GRID=((1.,0.),(0.,0.),(.5,0.),(1.5,0.),(2.,0.),(1.,.0625),(1.,.25),(1.,.5),(1.,1.))
ACTIONS=len(GRID)


def first(key):
    return ARMS[ARMS.index(key)//N*N]


def group(key):
    j=ARMS.index(first(key))
    return ARMS[j:j+N]


def origin(key):
    return "AXC"+str(ARMS.index(key)//N*N+7)


def config(key):
    i=ARMS.index(key)%N
    mode="uniform" if i==5 else "event" if i==2 or i>=6 else "none"
    return dict(rule=RULES[i],limit=5 if i<3 else ACTIONS,pairwise=i not in (0,3),
                replay=mode,noise_order=7<=i<=17 or i==19,noise_target=8<=i<=17 or i==19,
                feature=i-8 if 9<=i<=15 else 8 if i in (16,17,19) else 0,
                threshold=.18 if i in (17,19) else .03,draws=8 if i>=18 else 4)


def paths(a,change,aligned):
    # aligned is the raw-minus-PDV4 residual in normalized PDV4 coordinates.
    step=old.rms(a)*aligned-change
    return torch.stack([a+b*change+c*step for b,c in GRID],1)


def describe(waves,context,local):
    """Per-candidate temporal, phase and spectral statistics at native resolution."""
    b,k,n=waves.shape
    x=waves/old.rms(waves[:,0])[:,None]
    u=x[:,:1]
    delta=x-u
    def tiles(t):
        return t.reshape(b,k,16,-1)
    def power(t):
        return tiles(t.abs().square()).mean(-1)
    def phase(v,w):
        q=tiles(v*w.conj()/(v.abs()*w.abs()+1.e-4)).mean(-1)
        return q.real,q.imag
    amp=x.abs()
    past=F.pad(x[:,:,:-1],(1,0))
    spec=torch.fft.fft(tiles(x),norm="ortho")
    bands=spec.abs().square().view(b,k,16,4,-1).mean(-1).log1p().unbind(-1)
    z=tiles(delta*u.conj()).mean(-1)
    feat=torch.stack((power(x).log1p(),power(x.square()).log1p(),
                      tiles(amp).mean(-1),tiles(amp).std(-1,unbiased=False),
                      power(100*delta).log1p(),(100*z.real).asinh(),(100*z.imag).asinh(),
                      *phase(x,past),*phase(delta,u),*phase(x,u),*bands),-1)
    grid=waves.real.new_tensor(GRID)[None,:,None].expand(b,-1,16,-1)
    return context,local,torch.cat((feat,grid),-1)


def edge(scores):
    """An oriented pair and its reversal always have opposite scores."""
    return scores[:,:,None]-scores[:,None,:]


def select_index(score,cfg):
    limit=cfg["limit"]
    cost=score.new_tensor([0.]+[cfg["threshold"]+.02*abs(b-1.)+.20*c for b,c in GRID[1:limit]])
    return (score[:,:limit]-cost).argmax(1)


class Utility(nn.Module):
    def __init__(self):
        super().__init__()
        self.context=nn.Sequential(nn.LayerNorm(352),nn.Linear(352,96))
        self.local=nn.Sequential(nn.LayerNorm(60),nn.Linear(60,96))
        self.encode=nn.Sequential(nn.Conv1d(96,96,5,padding=2,groups=8),nn.SiLU(),
                                  nn.Conv1d(96,96,3,padding=1),nn.SiLU())
        self.candidate=nn.Sequential(nn.Linear(38,64),nn.SiLU(),nn.Linear(64,64))
        self.merge=nn.Sequential(nn.Linear(160,96),nn.SiLU(),nn.Linear(96,64),nn.SiLU())
        self.attention=nn.Linear(64,1)
        self.decoder=nn.Sequential(nn.LayerNorm(128),nn.Linear(128,64),nn.SiLU())
        self.value=nn.Linear(64,1)
        self.structure=nn.Linear(64,7)
        self.noise=nn.Conv1d(96,4,1)

    def specialize(self,i):
        self.cfg=config(ARMS[i])
        if not self.cfg["feature"]:
            self.structure=None
        if not self.cfg["noise_target"]:
            self.noise=None
        return self

    def forward(self,obs):
        context,local,actions=obs
        x=(self.context(context)[:,None]+self.local(local)).transpose(1,2)
        x=x+self.encode(x)
        a=actions[:,:self.cfg["limit"]]
        desc=self.candidate(torch.cat((a,a-a[:,:1]),-1))
        common=x.transpose(1,2)[:,None].expand(-1,a.size(1),-1,-1)
        slots=self.merge(torch.cat((common,desc),-1))
        code=(slots*self.attention(slots).softmax(2)).sum(2)
        z=self.decoder(torch.cat((code,code-code.mean(1,True)),2))
        logits=self.value(z).squeeze(-1)
        score=logits-logits[:,:1]
        aux=None if self.structure is None else self.structure(z)
        noise=None if self.noise is None else self.noise(x)
        return score,aux,noise

    def decide(self,obs):
        score=self(obs)[0]
        if not score.isfinite().all():
            raise FloatingPointError("Nonfinite utilities")
        return select_index(score,self.cfg)+1


class Recovery(old.Recovery):
    def __init__(self,key,n,source=None):
        nn.Module.__init__(self)
        self.key=key
        prev=old.Recovery(origin(key),n) if source is None else source
        self.parent,self.field,self.bank,self.anchor=prev.parent,prev.field,prev.bank,prev.heads[7]
        self.eval().requires_grad_(False)
        template=Utility()
        self.heads=nn.ModuleList([copy.deepcopy(template).specialize(i) for i in range(N)])

    @torch.no_grad()
    def observe(self,y,a):
        d,f=self.inputs(y,a)
        parts=self.bank(a,d,f)
        prior=self.anchor.predict(a,f,parts)[0]
        waves=paths(a,old.mix(parts,prior),f[3][:,1])
        return waves,describe(waves,f[0],f[1])

    @torch.no_grad()
    def proposals(self,y):
        a=self.parent(y)
        waves,obs=self.observe(y,a)
        decisions=torch.stack([head.decide(obs) for head in self.heads],1)
        return a,waves,decisions

    @torch.no_grad()
    def forward(self,y):
        a=self.parent(y)
        waves,obs=self.observe(y,a)
        idx=self.heads[ARMS.index(self.key)%N].decide(obs)-1
        return waves[torch.arange(len(a),device=a.device),idx]


def select(key,weights):
    return weights[:,ARMS.index(key)%N]


def choose(key,a,waves,weights):
    idx=select(key,weights)
    return waves[torch.arange(len(a),device=a.device),idx-1],idx[:,None].float()
