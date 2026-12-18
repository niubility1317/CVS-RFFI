"""Twin-conditioned utility for equal-energy native IQ corrections."""
import torch
from torch import nn
from torch.nn import functional as F
import joint_response as joint
import group_protection_run as control
from panel import TWIN_POLICY_ARMS as ARMS
from risk_field import FoldLinear,FOLDS

TIME=[j for j,(_,t,f) in enumerate(joint.GRID) if t and not f]
N=joint.N+2*len(TIME)
PAIRS=72
RULES=("base_time","base_matched","shared_time","adapted_time",
       "blend_time","blend_matched","blend_all","blend_direction")


def first(key):
    return ARMS[ARMS.index(key)//8*8]


def group(key):
    i=ARMS.index(first(key))
    return ARMS[i:i+8]


def config(key):
    g,j=divmod(ARMS.index(key),8)
    return dict(branches=7,noise=True,twins=g>=2,protect=bool(g%2),rule=RULES[j])


def expand(weights,atoms):
    # A time-only proposal and its two alternatives share the exact IQ edit energy.
    block=weights[:,TIME]
    def matched(index):
        other=weights[:,[index[j] for j in TIME]]
        def rms(w):
            return torch.bmm(w.to(atoms.dtype),atoms).abs().square().mean(2,True).sqrt()
        actual=rms(other)
        return torch.where(actual>1.e-12,other*(rms(block)/actual.clamp_min(1.e-12)),block)
    return torch.cat((weights,matched(control.FREQUENCY),matched(control.BOTH)),1)


class TwinSurface(nn.Module):
    def __init__(self):
        super().__init__()
        self.state=nn.Sequential(FoldLinear(joint.FEATURES,192),nn.SiLU(),FoldLinear(192,128),nn.SiLU())
        self.noise=FoldLinear(128,N*2)
        self.adjust=FoldLinear(N*2,128)
        self.output=FoldLinear(128,N*12)
        def low_rank():
            return nn.Sequential(FoldLinear(128,12),nn.SiLU(),FoldLinear(12,N*2))
        self.shared=low_rank()
        self.difference=low_rank()

    def forward(self,x):
        h=self.state(x[None].expand(FOLDS,-1,-1))
        d=self.noise(h)
        v=self.adjust(d.tanh())
        q=self.output(h+v)
        return (q.view(FOLDS,len(x),N,12),d.view(FOLDS,len(x),N,2),
                self.shared(h).view(FOLDS,len(x),N,2),
                self.difference(h+v).view(FOLDS,len(x),N,2))


def utilities(outputs,ref,*,population=False):
    q,_,common,residual=outputs
    expected=joint.local.nd.expected
    direct=torch.stack((expected(q)[0],expected(q[...,2:])[0]),-1)
    a,b=control.offset(direct,ref)
    # A common effect at the current reference need not vanish on the other twin.
    # Only the final relative decision, never the training label, is zeroed here.
    residual_gain=expected(residual)[0]*(2. if population else 1.)
    return torch.stack((.5*(a+b),expected(common)[0],residual_gain),-1)


def targets(delta,twins,population=None):
    both=torch.stack((delta.relu(),(-delta).relu()),-1)
    if not twins:
        return both,torch.zeros_like(both)
    if population is not None:
        # A rare reversal can differ from the group mean by almost two.
        d=.5*(delta-(population[...,0]-population[...,1]))
        return population,torch.stack((d.relu(),(-d).relu()),-1)
    mate=torch.cat((both[PAIRS:2*PAIRS],both[:PAIRS],both[2*PAIRS:]))
    d=delta-.5*((both+mate)[...,0]-(both+mate)[...,1])
    return .5*(both+mate),torch.stack((d.relu(),(-d).relu()),-1)


def class_weights(labels,rx):
    # Frequency estimates are recomputed independently without the held receiver.
    active=(torch.arange(FOLDS,device=rx.device)[:,None]!=rx[None]).float()
    counts=active@labels
    inverse=counts.clamp_min(1).rsqrt()
    return inverse*counts.sum(1,True)/(counts*inverse).sum(1,True).clamp_min(1.)


def policy_risk(policy,hit,ref,allowed,clean,proposals,weights,protect):
    delta=hit-hit.gather(1,ref[:,None])
    change=(policy*delta[None]).sum(2)*allowed
    n=allowed.sum(1)
    value=change.sum(1)/n
    if not protect:
        return value,(-value).relu()
    # Penalize both lost clean-class hits and excess assignment to the wrong class.
    false_negative=(-change@clean).relu()
    false_positive=proposals*(1.-hit[:,:,None])
    base=false_positive[torch.arange(len(hit),device=hit.device),ref]
    extra=torch.einsum("fbn,bnc->fbc",policy,false_positive)-base[None]
    excess=(extra*allowed[:,:,None]).sum(1).relu()
    return value,((false_negative+excess)*weights).sum(1)*.5/n


def objective(outputs,obs,stable,ref,rx,clean,proposals,weights,cfg,*,population=None):
    core,stats=joint.objective(outputs[:2],obs,stable,ref,rx,cfg,pairs=PAIRS)
    hit=obs[:,:,0]
    shared,residual=targets(hit-hit.gather(1,ref[:,None]),cfg["twins"],population)
    mask=(torch.arange(FOLDS,device=rx.device)[:,None]!=rx[None]).float()
    def measure(logits,truth):
        positive,negative=truth.unbind(2)
        event=positive+negative
        boost=joint.local.nd.BOOST
        main=F.binary_cross_entropy_with_logits(logits[...,0],event[None].expand_as(logits[...,0]),
                                              reduction="none",pos_weight=obs.new_tensor(boost))
        direction=F.softplus(-logits[...,1])*positive[None]+F.softplus(logits[...,1])*negative[None]
        return ((main+boost*direction).mean(2)*mask).sum(1)/mask.sum(1)
    common_loss=measure(outputs[2],shared)
    delta_loss=measure(outputs[3],residual)
    base,common,diff=utilities(outputs,ref,population=population is not None).unbind(-1)
    blend=.5*(base+common+diff)
    policy=(24.*blend.scatter(2,ref[None,:,None].expand(FOLDS,-1,1),0.)).softmax(2)
    value,cost=policy_risk(policy,hit,ref,mask,clean,proposals,weights,cfg["protect"])
    total=core+(.5*common_loss+.5*delta_loss+4.*(cost-value)).sum()
    stats[0]=total.detach()/FOLDS
    return total,torch.cat((stats,torch.stack([a.mean() for a in
                     (common_loss,delta_loss,value,cost)]).detach()))


def select(scores,ref,rule):
    base,shared,diff=scores.unbind(-1)
    blend=.5*(base+shared+diff)
    raw={"base_time":base,"base_matched":base,"shared_time":shared,
         "adapted_time":shared+diff,"blend_time":blend,"blend_matched":blend,
         "blend_all":blend,"blend_direction":blend}[rule]
    score=raw.scatter(2,ref[None,:,None].expand(len(raw),-1,1),0.)
    def lower(v):
        return v.mean(0)-v.std(0,unbiased=False)
    choices=[0,*TIME]
    if rule.endswith("matched"):
        choices.extend(range(joint.N,N))
    elif rule=="blend_all":
        choices=list(range(N))
    ids=ref.new_tensor(choices)
    best,ix=lower(score).index_select(1,ids).max(1)
    result=torch.where(best>0,ids[ix],ref)
    if rule!="blend_direction":
        return result
    # Compare the two measured, equal-amplitude alternatives to the chosen time step.
    i=(ix-1).clamp_min(0)
    alternatives=torch.stack((result,joint.N+i,joint.N+len(TIME)+i),1)
    candidates=score.gather(2,alternatives[None].expand(len(score),-1,-1))
    diff=lower(candidates-candidates[:,:,:1])
    use=diff.argmax(1)
    proposed=alternatives.gather(1,use[:,None]).flatten()
    return torch.where((best>0)&(ix>0),proposed,result)


def choose(key,z,options,scores):
    atoms,w,ref=options
    pick=select(scores,ref,config(key)["rule"])
    weights=w[torch.arange(len(z),device=z.device),pick]
    return z+(weights[:,:,None]*atoms).sum(1),weights


class Recovery(joint.Recovery):
    def __init__(self,key,n):
        super().__init__(joint.ARMS[0],n)
        first(key)
        self.key=key
        self.head=TwinSurface()

    @torch.no_grad()
    def prepare(self,y):
        z,(atoms,w,ref),x=super().prepare(y)
        return z,(atoms,expand(w,atoms),ref),x

    @torch.no_grad()
    def proposals(self,y):
        z,options,x=self.prepare(y)
        return z,options,utilities(self.head(x),options[2])

    def forward(self,y):
        return choose(self.key,*self.proposals(y))[0]
