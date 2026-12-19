"""Two complementary native-IQ experts, with a separate zero-action decision."""
import torch
from torch import nn
from torch.nn import functional as F
from coherent_consensus import phase_tie
from iq_inverse import delay
from detail_residual import Block,render_pair,rms
from branch_calibration import Recovery as Parent
from panel import FINGERPRINT_EXPERT_ARMS as ARMS

N=3
RULES=("temporal","nonlinear","select","joint")
BINS=16


def first(key):
    return ARMS[ARMS.index(key)//4*4]


def group(key):
    i=ARMS.index(first(key))
    return ARMS[i:i+4]


def config(key):
    g,j=divmod(ARMS.index(key),4)
    return dict(specialize=bool(g%2),paired=g>=2,rule=RULES[j])


def bounded(z,limit):
    power=z.abs().square().mean(-1,True)
    return z/(1.+power/limit**2).sqrt()


def orthogonal(v,u):
    gain=(v*u.conj()).sum(1,True)/u.abs().square().sum(1,True).clamp_min(1.e-9)
    return v-gain*u


def basis(y,a,b):
    u=a/rms(a)
    raw=y/rms(y)
    shift=torch.zeros_like(u.real[:,:1])
    base,score=phase_tie(u,raw,shift)
    early,alt=phase_tie(u,delay(raw,-24),1.-shift)
    delta=torch.where(alt>score,early,base)-u
    diff=(b-a)/rms(a)
    # Six off-centre FIR taps and an aligned observed innovation.
    taps=F.pad(u,(3,3)).unfold(1,7,1).transpose(1,2)
    temporal=torch.cat((taps[:,:3],taps[:,4:],delta[:,None]),1)
    envelope=(u.abs().square()-1.).clamp(-1.,3.)
    short=F.avg_pool1d(envelope[:,None],5,1,2).squeeze(1)
    long=F.avg_pool1d(envelope[:,None],33,1,16).squeeze(1)
    nonlinear=torch.stack((u*envelope,u*(envelope-short),u*short,u*(short-long),
                           delta*envelope,4*diff,u*envelope.square()*.25),1)
    signals=torch.stack((u,raw,delta,4*diff,taps[:,4]-taps[:,2],u*envelope,
                         u*short,u*(short-long)),1)
    return u,temporal,nonlinear,torch.cat((signals.real,signals.imag),1)


class LocalFilter(nn.Module):
    """Four learned complex basis filters, modulated independently at every sample."""
    def __init__(self):
        super().__init__()
        self.weights=nn.Parameter(.2*torch.randn(4,7,2))
        self.mixer=nn.Sequential(Block(2),nn.Conv1d(32,8,1))
        nn.init.normal_(self.mixer[-1].weight,std=.012)
        nn.init.zeros_(self.mixer[-1].bias)

    def forward(self,h,bank,u):
        t=self.weights
        w=torch.complex(t[:,:,0],t[:,:,1])
        v=torch.matmul(w,bank)
        re,im=self.mixer(h).chunk(2,1)
        signal=(v*torch.complex(re,im)).sum(1)
        return bounded(.01*orthogonal(signal,u),.02)


class Experts(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode=nn.Sequential(nn.Conv1d(16,32,5,padding=2),Block(1),Block(4),Block(16),Block(64))
        self.context=nn.Sequential(nn.Conv1d(64,48,3,padding=1),nn.SiLU(),nn.Conv1d(48,32,3,padding=1))
        self.temporal=LocalFilter()
        self.nonlinear=LocalFilter()
        self.noise=nn.Conv1d(32,1,1)
        self.decision=nn.Sequential(nn.Linear(64*BINS,192),nn.SiLU(),nn.Linear(192,96),
                                    nn.SiLU(),nn.Linear(96,6))

    def forward(self,y,a,b):
        u,taps,memory,x=basis(y,a,b)
        h=self.encode(x)
        seq=h.reshape(len(y),32,BINS,-1)
        features=torch.cat((seq.mean(3),seq.std(3,unbiased=False)),1)
        ctx=self.context(features)
        h=h+F.interpolate(ctx,size=h.size(2),mode="linear",align_corners=False)
        first_edit=self.temporal(h,taps,u)
        second_edit=self.nonlinear(h,memory,u)
        joint=bounded(first_edit+second_edit,.025)
        edits=torch.stack((first_edit,second_edit,joint),1)*rms(a)[:,None]
        # The ranking target is moving. Do not let the decision loss steer the edits.
        decision=self.decision(F.layer_norm(features.detach().flatten(1),(64*BINS,)))
        return edits,decision,self.noise(ctx).squeeze(1)


def select(key,scores):
    rule=config(key)["rule"]
    if rule!="select":
        return torch.full((len(scores),),{"temporal":1,"nonlinear":2,"joint":3}[rule],
                          dtype=torch.long,device=scores.device)
    rank=scores[:,:3].tanh()
    stable,benefit,harm=scores[:,3:].softmax(1).unbind(1)
    value,index=rank.max(1)
    return torch.where(value+.5*(benefit-harm)>0.,index+1,0)


def choose(key,a,edits,scores):
    idx=select(key,scores)
    change=edits[torch.arange(len(a),device=a.device),(idx-1).clamp_min(0)]
    return torch.where(idx[:,None]>0,a+change,a),idx[:,None].float()


class Recovery(nn.Module):
    def __init__(self,key,n):
        super().__init__()
        first(key)
        self.key=key
        self.parent=Parent("BCL24",n)
        self.editor=Experts()

    @torch.no_grad()
    def proposals(self,y):
        a,b=render_pair(*self.parent.proposals(y))
        edits,scores,_=self.editor(y,a,b)
        return a,edits,scores

    def forward(self,y):
        return choose(self.key,*self.proposals(y))[0]
