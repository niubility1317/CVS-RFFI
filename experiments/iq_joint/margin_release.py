"""Single-packet complex corrections, with controlled branch and physical-mode ablations."""
import copy
import torch
from torch import nn
import conditional_residual as prior
from window_action import Recovery as SharedRecovery, rms
from panel import MARGIN_RELEASE_ARMS as ARMS

BRANCHES=("sequence","tf","pa","response")
MODES=("amplitude","image","cubic","ramp")
RULES=tuple("only_"+b for b in BRANCHES)+tuple("omit_"+b for b in BRANCHES)+(
    "conditional","protect","recover","boundary")+tuple("release_"+k for k in MODES)+(
    "multiscale","multiscale_boundary","four_draws","cross_pair")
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
    return dict(rule=RULES[i],strata=i<12,twins=i<12,fixed_half=i>=16,multiscale=i>=16,
                draws=4 if i>=18 else 2,cross_pair=i==19,
                release=MODES[i-12] if 12<=i<16 else "none",
                layer_indices=[j for j in range(4) if active(i,j)],
                boundary=i==11 or i>=17,protect=i!=10 and (i<12 or i>=17),
                rescue=i!=9 and (i<12 or i>=17))


def active(i,j):
    if i<4:
        return i==j
    if i<8:
        return i-4!=j
    return i<12 or i>=17


def partial_project(a,v,skip):
    # R152 B's global projection, retaining the three non-ablated constraints.
    u=a/rms(a)
    t=torch.linspace(-1.,1.,a.shape[-1],device=a.device,dtype=a.real.dtype)
    basis=(u,u.conj(),u*(u.abs().square()-1.),u*t)
    span=torch.stack([q for i,q in enumerate(basis) if i!=skip],1)
    span=span/(span.abs().square().sum(2,True)+1.e-6).sqrt()
    gram=span.conj()@span.transpose(1,2)
    rhs=span.conj()@v[:,:,None]
    ridge=1.e-4*torch.eye(3,dtype=a.dtype,device=a.device)
    coeff=torch.linalg.solve(gram+ridge,rhs)
    return v-(coeff.transpose(1,2)@span)[:,0]


class MultiScale(nn.Module):
    """Channel mixing plus three temporal scales and local complex basis coefficients."""
    def __init__(self):
        super().__init__()
        self.lift=nn.Sequential(nn.Conv1d(16,48,5,padding=2),nn.SiLU())
        self.branches=nn.ModuleList([
            nn.Sequential(nn.Conv1d(48,48,7,padding=3*d,dilation=d,groups=48),
                          nn.SiLU(),nn.Conv1d(48,16,1),nn.SiLU()) for d in (1,4,16)])
        self.merge=nn.Sequential(nn.Conv1d(96,48,1),nn.SiLU(),nn.Conv1d(48,12,1))
        nn.init.zeros_(self.merge[-1].weight)
        nn.init.zeros_(self.merge[-1].bias)

    def forward(self,signals):
        z=self.lift(signals)
        return self.merge(torch.cat([z]+[path(z) for path in self.branches],1))


class Direction(prior.Correction):
    def __init__(self,template,wide,i):
        super().__init__(template,3 if i>=16 else 0)
        self.skip=i-12 if 12<=i<16 else None
        if i>=16:
            self.extra=copy.deepcopy(wide)

    def forward(self,a,d,features):
        if self.skip is None:
            return super().forward(a,d,features)
        base,weights,_=self.gains(a,d,features)
        re,im=self.extra(features[2]).chunk(2,1)
        v=(torch.complex(re,im)*features[3]).sum(1)*(.01*rms(a))
        fresh=partial_project(a,v,self.skip)
        return base+fresh,weights,fresh


class Recovery(SharedRecovery):
    def __init__(self,key,n,source=None):
        super().__init__(prior.ARMS[8*(ARMS.index(key)//N)],n,source)
        self.key=key
        wide=MultiScale()
        self.heads=nn.ModuleList([Direction(self.heads[5],wide,i) for i in range(N)])

    @torch.no_grad()
    def forward(self,y):
        a=self.parent(y)
        d,x=self.inputs(y,a)
        return a+self.heads[ARMS.index(self.key)%N](a,d,x)[0]


def select(key,weights):
    return torch.full((len(weights),),ARMS.index(key)%N+1,device=weights.device,dtype=torch.long)


def choose(key,a,waves,weights):
    return waves[:,ARMS.index(key)%N],select(key,weights)[:,None].float()
