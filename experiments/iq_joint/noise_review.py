"""Independent source calibration and a post-selection verifier. Only one IQ input."""
import copy
import torch
from torch import nn
from torch.nn import functional as F
import path_contrast as prev
from event_replay import GRID,ACTIONS
from panel import NOISE_REVIEW_ARMS as ARMS

RULES=("fixed_power","gaussian","original_fixed","original_gaussian","all_draws",
       "family","partial","protected","agreement","uncertainty","winner","all_choices",
       "replay","time","noise","impact","long","long_guard","rank_two","rank_two_guard")
N=len(RULES)
TRAIN=tuple(range(10,17))
BASE=(*range(17),16,15,16)


def first(key):
    return ARMS[ARMS.index(key)//N*N]


def group(key):
    j=ARMS.index(first(key))
    return ARMS[j:j+N]


def origin(key):
    return "PXC"+str(ARMS.index(key)//N*N+10)


def config(key):
    i=ARMS.index(key)%N
    j=BASE[i]
    return dict(rule=RULES[i],source_index=j,limit=ACTIONS,calibrated=True,
                replay="none" if j<10 else "uniform" if j<12 else "event",
                verifier=j>=10,winner_only=j==10,local=j>=13,noise_target=j>=14,
                impact=j>=15,draws=0 if j<10 else 8 if j==16 else 4,
                guard=.10 if i in (7,17,19) else 0.,shortlist=2 if i>=18 else 1,
                threshold=0.)


def net(prob,guard=0.):
    return prob[...,0]*(2.*prob[...,1]-1.-guard)


def shrinkage(local,pooled,support):
    weight=support/(support+80.)
    return local*weight[:,None]+pooled*(1.-weight[:,None])


def select_index(score,cfg):
    return score[:,:cfg["limit"]].argmax(1)


def veto(proposal,prob,k,guard):
    # Retain the old H whenever every shortlisted alternative fails either test.
    best=proposal.topk(k,dim=1).indices
    eligible=torch.zeros_like(proposal,dtype=torch.bool).scatter_(1,best,True)
    value=torch.minimum(proposal,net(prob,guard))
    return torch.where(eligible,value,value.clamp_max(0.))


class Verify(nn.Module):
    def __init__(self):
        super().__init__()
        self.summary=nn.Sequential(nn.LayerNorm(14),nn.Linear(14,64),nn.SiLU(),nn.Linear(64,64))
        self.local=nn.Sequential(nn.LayerNorm(83),nn.Linear(83,64),nn.SiLU())
        self.filter=nn.Sequential(nn.Conv1d(64,64,3,padding=1,groups=8),nn.SiLU(),
                                  nn.Conv1d(64,64,3,padding=2,dilation=2),nn.SiLU())
        self.attention=nn.Linear(64,1)
        self.merge=nn.Sequential(nn.LayerNorm(128),nn.Linear(128,64),nn.SiLU(),
                                 nn.Linear(64,48),nn.SiLU())
        self.events=nn.Linear(48,2)
        self.noise=nn.Linear(64,4)
        self.effect=nn.Linear(48,4)
        with torch.no_grad():
            self.events.bias[0]=-4.

    def specialize(self,i):
        self.cfg=config(ARMS[i])
        for name in ("summary","local","filter","attention","merge","events","noise","effect"):
            if (not self.cfg["verifier"] or
                    (name in ("local","filter","attention") and not self.cfg["local"]) or
                    (name=="effect" and not self.cfg["impact"]) or
                    (name=="noise" and not self.cfg["noise_target"])):
                setattr(self,name,None)
        return self

    def predict(self,obs):
        info,context,descriptors=obs
        h=self.summary(info)
        prediction=None
        if self.local is not None:
            shared=context[:,None].expand(-1,8,-1,-1)
            block=self.local(torch.cat((shared,descriptors),-1))
            detail=self.filter(block.flatten(0,1).transpose(1,2)).transpose(1,2).reshape_as(block)
            seq=detail+block
            h=h+(seq*self.attention(seq).softmax(2)).sum(2)
            if self.noise is not None:
                prediction=self.noise(seq.mean(1)).transpose(1,2)
        z=self.merge(torch.cat((h,h-h.mean(1,True)),2))
        return self.events(z),prediction,None if self.effect is None else self.effect(z).tanh()

    def forward(self,features):
        proposals,obs=features
        i=self.cfg["source_index"]
        if self.events is None:
            utility=proposals[:,i]
        else:
            prob=self.predict(obs)[0].sigmoid()
            utility=veto(proposals[:,6],prob,self.cfg["shortlist"],self.cfg["guard"])
        return F.pad(utility,(1,0)),None,None


class Recovery(prev.Recovery):
    def __init__(self,key,n,source=None):
        nn.Module.__init__(self)
        self.key=key
        src=prev.Recovery(origin(key),n) if source is None else source
        self.parent,self.field,self.bank,self.anchor=src.parent,src.field,src.bank,src.anchor
        self.predictor=src.heads[10]
        self.eval().requires_grad_(False)
        self.register_buffer("coefficients",torch.zeros(8,4,8,2))
        self.coefficients[:,1].fill_(1.)
        self.register_buffer("support",torch.zeros(8))
        template=Verify()
        self.heads=nn.ModuleList([copy.deepcopy(template).specialize(i) for i in range(N)])

    @torch.no_grad()
    def base(self,y,a):
        return super().observe(y,a)

    def proposals_from(self,evidence):
        mean,scale,weight,offset=self.coefficients.unbind(1)
        prob=(((evidence[:,None]-mean)/scale)*weight+offset).sigmoid()
        separate=net(prob)
        pooled=shrinkage(prob[:,4],prob[:,5],self.support)
        across=separate[:,[0,1,6,7]]
        main=net(pooled)
        scores=torch.cat((separate[:,:6],main[:,None],net(pooled,.10)[:,None],
                          across.amin(1,True),main[:,None]-across.std(1,keepdim=True,unbiased=False)),1)
        return scores,pooled,across.std(1,unbiased=False)

    @torch.no_grad()
    def observe(self,y,a):
        waves,f=self.base(y,a)
        raw,evidence,impact,noise=self.predictor.signals(f)
        scores,prob,dispersion=self.proposals_from(evidence)
        top=scores[:,6].amax(1,True)
        coord=y.real.new_tensor(GRID[1:])[None].expand(len(y),-1,-1)
        info=torch.cat((raw[:,1:,None],evidence,(impact[:,1:]-impact[:,:1]).tanh(),prob,
                        50.*scores[:,6,:,None],50.*(scores[:,6]-top)[:,:,None],
                        50.*dispersion[:,:,None],coord),2)
        context=torch.cat((f[1],noise.transpose(1,2)),2)
        desc=f[2][:,1:]-f[2][:,:1]
        return waves,(scores,(info,context,desc))

    @torch.no_grad()
    def proposals(self,y):
        a=self.parent(y)
        waves,features=self.observe(y,a)
        scores=torch.stack([head(features)[0] for head in self.heads],1)
        if not scores.isfinite().all():
            raise FloatingPointError("Nonfinite verified choices")
        return a,waves,scores.argmax(2)+1

    @torch.no_grad()
    def forward(self,y):
        a=self.parent(y)
        waves,features=self.observe(y,a)
        v=self.heads[ARMS.index(self.key)%N](features)[0]
        if not v.isfinite().all():
            raise FloatingPointError("Nonfinite scores")
        return waves[torch.arange(len(y),device=y.device),v.argmax(1)]


def select(key,weights):
    return weights[:,ARMS.index(key)%N]


def choose(key,a,waves,weights):
    idx=select(key,weights)
    return waves[torch.arange(len(a),device=a.device),idx-1],idx[:,None].float()
