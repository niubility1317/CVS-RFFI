"""Measure gain and harm along several physical lengths of one native-IQ edit."""
import torch
from torch import nn
from torch.nn import functional as F
import native_detail as nd
from risk_field import FOLDS,FoldLinear
from signed_risk import Recovery as Parent
from panel import STEP_RESPONSE_ARMS as ARMS

RULES=("unit","unit_norm","global","signed","signed_norm","cross_norm")
LENGTHS=(-.5,.125,.375,1.)
BASIS=nd.START-1
DIRECTIONS=nd.N-BASIS
K=len(LENGTHS)


def first(key):
    return ARMS[ARMS.index(key)//6*6]


def group(key):
    j=ARMS.index(first(key))
    return ARMS[j:j+6]


def config(key):
    i,j=divmod(ARMS.index(key),6)
    return dict(identity=i>=1,counterfactual=i>=2,swap=i==3,rule=RULES[j])


def interventions(z,waves,s):
    # Hold the estimated SRK1 state of the *actual packet* fixed for both branches.
    d=waves[:,BASIS:]-z[:,None]
    grid=z[:,None,None]+d[:,:,None]*z.real.new_tensor(LENGTHS[:-1])[None,None,:,None]
    stable=nd.transplant(s,z)[0][:,BASIS:]
    return torch.cat((grid.flatten(1,2),stable),1)


def unpack(observed,extra):
    prior=observed[:,0:1]
    raw=observed[:,1:2]
    full=observed[:,1+BASIS:]
    partial=extra[:,:DIRECTIONS*(K-1)].reshape(len(extra),DIRECTIONS,K-1,4)
    reference=extra[:,-DIRECTIONS:]
    responses=torch.cat((partial,full[:,:,None]),2)
    return prior,raw,responses,full-reference


class Curve(nn.Module):
    """One response curve per region with a hidden intervention-effect estimate."""
    def __init__(self):
        super().__init__()
        self.local=nn.Sequential(FoldLinear(nd.FEATURES,96),nn.SiLU(),FoldLinear(96,96))
        self.context=nn.Sequential(FoldLinear(2048,128),nn.SiLU(),FoldLinear(128,96))
        self.impact=nn.Sequential(FoldLinear(192,64),nn.SiLU(),FoldLinear(64,4))
        self.inject=FoldLinear(4,96)
        self.state=FoldLinear(96,4)
        self.head=nn.Sequential(FoldLinear(192,128),nn.SiLU(),FoldLinear(128,K*5))

    def forward(self,x,iq):
        b=len(x)
        f=self.local(x.flatten(0,1)[None].expand(FOLDS,-1,-1)).reshape(FOLDS,b,nd.N,96)
        c=self.context(iq[None].expand(FOLDS,-1,-1))+f.mean(2)
        h=f[:,:,BASIS:]
        target=self.impact(torch.cat((h,c[:,:,None].expand_as(h)),3).flatten(1,2))
        impact=target.view(FOLDS,b,DIRECTIONS,4)
        v=F.silu(h+c[:,:,None]+self.inject(target.tanh()).reshape_as(h))
        shared=v.mean(2,True).expand_as(v)
        scores=self.head(torch.cat((v,shared),3).flatten(1,2)).reshape(FOLDS,b,DIRECTIONS,K,5)
        return scores,impact,self.state(c)


def exchange(effect):
    return torch.cat((effect[24:48],effect[:24],effect[48:]),0)


def objective(output,observed,extra,rx,cfg,*,importance=None):
    scores,impact,status=output
    ref,raw,points,effect=unpack(observed,extra)
    diff=points-ref[:,:,None]
    change=diff[...,0]
    mask=(torch.arange(FOLDS,device=rx.device)[:,None]!=rx[None]).float()
    # Fixed denominators keep the inverse-probability loss unbiased per receiver.
    measure=mask if importance is None else mask*importance[None]
    def reduce(per):
        return (per*measure).sum(1)/mask.sum(1).clamp_min(1)
    def bce(logit,truth,weight):
        return F.binary_cross_entropy_with_logits(logit,truth[None].expand_as(logit),
                  reduction="none",pos_weight=logit.new_tensor(weight))
    event=bce(scores[...,0],change.abs(),nd.BOOST)
    side=bce(scores[...,1],change.relu(),1.)*change.abs()[None]*nd.BOOST
    risk=reduce((event+side).mean((2,3)))
    weights=scores.new_tensor([1.,32.,32.])
    errors=(scores[...,2:].tanh()-(diff[...,1:]*weights).tanh()[None]).square()
    margin=reduce(errors[...,0].mean((2,3)))
    features=reduce(errors[...,1:].mean((2,3,4)))
    role=(2*ref[:,0,0]+raw[:,0,0]).long()
    keep=reduce(F.cross_entropy(status.transpose(1,2),role[None].expand(FOLDS,-1),reduction="none"))
    # Signed response to replacing y by the matched pre-noise s, at the same z.
    # Only this auxiliary effect label is permuted in the negative control.
    if cfg["swap"]:
        effect=exchange(effect)
    target=torch.cat((effect[:,:,:1],(effect[:,:,1:]*weights).tanh()),2)
    residual=impact.tanh()-target[None]
    power=scores.new_tensor([8.,1.,1.,1.])
    causal=reduce((residual.square()*power).mean((2,3)))
    a,b=slice(0,24),slice(24,48)
    both=mask[:,a]*mask[:,b]
    pair=((residual[:,a]-residual[:,b]).square()*power).mean((2,3))
    joint=both if importance is None else both*importance[None,a]
    paired=(pair*joint).sum(1)/both.sum(1).clamp_min(1.)
    total=risk+.25*margin+float(cfg["identity"])*(.5*features+.25*keep)
    total=total+float(cfg["counterfactual"])*(.5*causal+.25*paired)
    return total.sum(),torch.stack([q.mean() for q in
             (total,risk,margin,features,keep,causal,paired)]).detach()


def direction_steps(scores,full):
    utility,prob=scores.unbind(-1)
    lower=utility.mean(0)-utility.std(0,unbiased=False)
    if full:
        lower=lower[...,-1:]
        prob=prob[...,-1:]
    best,index=lower.max(2)
    step=best.new_tensor((1.,) if full else LENGTHS)[index]
    chance=prob.mean(0).gather(2,index[:,:,None]).squeeze(-1)
    trust=(best/chance.clamp_min(1.e-6)).clamp(0,1)
    lengths=step*(best>0)
    return best,lengths,trust


def weights(rule,scores,atoms):
    unit=direction_steps(scores,True)
    flex=direction_steps(scores,False)
    if rule=="global":
        return F.pad(flex[1][:,:1],(0,DIRECTIONS-1))
    _,step,trust=unit if rule in ("unit","unit_norm","cross_norm") else flex
    w=.5*step[:,1:]*trust[:,1:]
    if rule in ("unit_norm","signed_norm","cross_norm"):
        # Match to the RMS of the highest-scoring single-site signed action.
        best,lengths,_=unit if rule=="unit_norm" else flex
        idx=best[:,1:].argmax(1)+1
        mass=atoms.abs().square().mean(2).sqrt()
        goal=(mass*lengths.abs()).gather(1,idx[:,None])
        original=(w[:,:,None]*atoms[:,1:]).sum(1).abs().square().mean(1,True).sqrt()
        w=w*torch.where(original>0,goal/original.clamp_min(1.e-20),torch.zeros_like(goal))
    return F.pad(w,(1,0))


def choose(key,z,atoms,scores):
    w=weights(config(key)["rule"],scores,atoms)
    return z+(w[:,:,None]*atoms).sum(1),w


class Recovery(nn.Module):
    def __init__(self,key,n):
        super().__init__()
        first(key)
        self.key=key
        self.parent=Parent("SRK1",n).eval().requires_grad_(False)
        self.head=Curve()

    @torch.no_grad()
    def proposals(self,y):
        z=self.parent(y)
        waves,coherence=nd.transplant(y,z)
        x=nd.local_features(y,z,waves,coherence)
        iq=nd.waveform(self.parent.library.dsp,y,z)
        logits=self.head(x,iq)[0]
        return z,waves[:,BASIS:]-z[:,None],torch.stack(nd.expected(logits),-1)

    def forward(self,y):
        return choose(self.key,*self.proposals(y))[0]
