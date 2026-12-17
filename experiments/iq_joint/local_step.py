"""Counterfactual step response with explicit abstention on disjoint TF cells."""
import torch
from torch import nn
from torch.nn import functional as F
from iq_inverse import power,delay
from coherent_consensus import phase_tie
from path_replay import PathEditor,rms
from temporal_critic import CriticInverse
from risk_field import FoldLinear,FOLDS
from panel import LOCAL_STEP_ARMS as ARMS

PROPOSALS=("HX8","HX9","HX10","HX11")
STEPS=(.25,.5,1.)
CELLS=64


def design(key):
    if key not in ARMS:
        raise ValueError("Unknown local step policy")
    idx=ARMS.index(key)
    return bool(idx&8),bool(idx&4),bool(idx&2),bool(idx&1)


def first(key):
    design(key)
    return ARMS[ARMS.index(key)&~3]


def group(key):
    start=ARMS.index(first(key))
    return ARMS[start:start+4]


def analysis(w):
    # 8 ordered time intervals, 16-sample orthonormal transforms, 8 frequency pairs.
    b,q,n=w.shape
    u=torch.fft.fft(w.reshape(b,q,8,-1,16),norm="ortho")
    return u.reshape(b,q,8,-1,8,2).transpose(3,4).reshape(b,q,CELLS,-1)


def synthesize(parts):
    b,q=parts.shape[:2]
    block=parts.reshape(b,q,8,8,-1,2).transpose(3,4).reshape(b,q,-1,16)
    return torch.fft.ifft(block,norm="ortho").flatten(2)


def dot(x,y):
    return (x.conj()*y).mean(-1)


def energy(x):
    return power(x).mean(-1)


def cosine(x,y):
    return dot(x,y)/(energy(x)*energy(y)).clamp_min(1.e-22).sqrt()


def describe(y,base,changes):
    scale=rms(base)
    flag=torch.zeros_like(scale)
    direct,a=phase_tie(base,y,flag)
    shifted,b=phase_tie(base,delay(y,-24),1.-flag)
    aligned=torch.where(b>a,shifted,direct)
    v=analysis(torch.stack((base/scale,aligned/scale,(aligned-base)/scale,y/rms(y)),1))
    z,rx,gap,original=v.split(1,1)
    delta=analysis(changes/scale[:,None])
    template=energy(delta)
    parts=[]
    for field in (z,rx,gap,original,delta):
        parts.append((energy(field)+1.e-9).log()/6.)
    for left,right in ((z,rx),(z,delta),(rx,delta),(gap,delta),(z,z.conj()),(delta,delta.conj())):
        c=cosine(left,right)
        parts.extend((c.real,c.imag))
    parts.extend((a[:,:,None],b[:,:,None]))
    features=torch.stack([p.expand_as(template) for p in parts],-1)
    return features,delta*scale[:,None,:,None]


def combine(base,delta,weights):
    # Always represent zero by exactly zero update, without a round-trip of the anchor.
    update=synthesize((delta*weights.unsqueeze(-1)).sum(1,keepdim=True))
    return base+update[:,0]


class Pool(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.base=CriticInverse("TC1",n)
        self.edits=nn.ModuleList([PathEditor(k) for k in PROPOSALS])
        self.eval().requires_grad_(False)

    def forward(self,y):
        z=self.base(y)
        changes=torch.stack([m(y,z)[0]-z for m in self.edits],1)
        inputs,delta=describe(y,z,changes)
        return z,changes,inputs,delta


def effects(logits,teacher):
    # Step zero comes first. All remaining options are evaluated on exactly the same packet.
    p=teacher.softmax(1)
    conf,label=p.max(1,True)
    kl=F.kl_div(logits.log_softmax(-1),p[:,None].expand_as(logits),reduction="none").sum(-1).clamp_min(0.)
    relative=(kl[:,:1]-kl[:,1:])/(kl[:,:1]+kl[:,1:]+.05)
    hit=(logits.argmax(-1)==label).float()
    flip=hit[:,1:]-hit[:,:1]
    pos=logits.gather(2,label[:,None].expand(-1,logits.size(1),-1)).squeeze(2)
    others=logits.masked_fill(F.one_hot(label,logits.size(2)).bool(),-torch.inf)
    margin=(pos-others.amax(-1)).clamp(-3,3)
    diff=(margin[:,1:]-margin[:,:1])/6.
    joint=.4*relative+.4*flip+.2*diff
    return (conf[:,:,None]*torch.stack((relative,joint),2)).reshape(len(logits),4,3,2)


def local_reference(delta,gradient,base,target,y,s):
    # Identity directions in the restoration frame, noise and signal power in receiver time.
    descent=analysis(-gradient[:,None])
    alignment=cosine(descent,delta).real
    error=analysis((target-base)[:,None])
    frame=energy(error)
    change=2*dot(error,delta).real-energy(delta)
    wave=change/(frame+energy(delta)+.01*power(base).mean(1)[:,None,None])
    v=analysis(torch.stack((y-s,s),1))
    noise,signal=energy(v).unbind(1)
    fraction=noise/(noise+signal+1.e-8)
    return torch.stack((alignment,wave,fraction[:,None].expand_as(wave)),-1)


class Trust(nn.Module):
    """Independent leave-one-source-receiver-out estimates, no RX ID in forward."""
    def __init__(self):
        super().__init__()
        self.register_buffer("ids",torch.eye(4))
        self.register_buffer("steps",torch.tensor(STEPS))
        self.encoder=nn.Sequential(FoldLinear(23,48),nn.SiLU(),FoldLinear(48,32),nn.SiLU())
        self.context=nn.Sequential(FoldLinear(4*32,48),nn.SiLU(),FoldLinear(48,20))
        self.response=nn.Sequential(FoldLinear(48,48),nn.SiLU(),FoldLinear(48,3))

    def forward(self,x):
        b=x.size(0)
        codes=self.ids[None,:,None].expand(b,4,CELLS,4)
        t=torch.cat((x,codes),-1).flatten(0,2)
        h=self.encoder(t[None].expand(FOLDS,-1,-1)).reshape(FOLDS,b,4,8,8,32)
        local=torch.cat((h,h.mean(3,True).expand_as(h),h.mean(4,True).expand_as(h),
                         h.mean(2,True).expand_as(h)),-1)
        v=self.context(local.flatten(1,4)).reshape(FOLDS,b,4,CELLS,20)
        rep,attn,fields=v.split((16,1,3),-1)
        pooled=(attn.softmax(3)*rep).sum(3)
        group=torch.cat((pooled,rep.mean(3),pooled-pooled.mean(2,True)),3)
        scores=self.response(group.flatten(1,2)).reshape(FOLDS,b,4,3)
        return scores,fields

    def allocate(self,key,scores,fields):
        _,physics,local,consensus=design(key)
        benefit=scores.amin(0) if consensus else scores.mean(0)
        # The origin has a fixed reserve, so the accepted total correction can shrink to zero.
        good=benefit.relu()
        weights=(good*self.steps).sum(2)/(good.sum((1,2))[:,None]+.02)
        if not local:
            return weights.unsqueeze(2).expand(-1,-1,CELLS)
        identity,wave,noise=fields.mean(0).unbind(-1)
        support=identity
        if physics:
            support=support+.2*wave.tanh()*noise.sigmoid()
        step=(.5+3.*support).clamp(0.,1.)
        return weights[:,:,None]*step


def loss_function(key,estimate,targets,labels,rx):
    joint,physics,_,_=design(key)
    scores,fields=estimate
    desired=targets[...,int(joint)]
    # Keep the reference at zero and train on actual gain rather than a forced winner.
    err=(scores-desired.unsqueeze(0)).square().mean((2,3))
    directions=(fields[...,0]-labels[None,...,0]).square().mean((2,3))
    cost=err+.03*directions
    if physics:
        wave=(fields[...,1]-labels[None,...,1]).square().mean((2,3))
        noise=(fields[...,2].sigmoid()-labels[None,...,2]).square().mean((2,3))
        cost=cost+.03*(wave+noise)
    keep=(torch.arange(FOLDS,device=rx.device)[:,None]!=rx[None]).float()
    return ((cost*keep).sum(1)/keep.sum(1)).sum()


class Recovery(nn.Module):
    def __init__(self,key,n):
        super().__init__()
        design(key)
        self.key=key
        self.pool=Pool(n)
        self.trust=Trust()

    def source_omissions(self):
        return ["raw","full","anchor"]

    def forward(self,y,*,omit=""):
        if omit=="anchor":
            return self.pool.base(y)
        base,_,x,delta=self.pool(y)
        weights=self.trust.allocate(self.key,*self.trust(x))
        return combine(base,delta,weights)
