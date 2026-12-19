"""Cross-condition reference distillation and a complementary IQ repair path."""
import torch
from torch import nn
from torch.nn import functional as F
import contrast_geometry as frozen
from native_pair import Channel,aligned_difference,rms
from panel import MULTI_REFERENCE_ARMS as ARMS

N=4
PARENT="CGE16"
RULES=("raw_ref","base_ref","excluded_ref","posterior","new_wave","new_safe","protected","combined")
TEACHERS=("clean","clean","same_one","same_four","within","one_scene","many_scene","many_scene")


def first(key):
    return ARMS[ARMS.index(key)//8*8]


def group(key):
    start=ARMS.index(first(key))
    return ARMS[start:start+8]


def config(key):
    i=ARMS.index(key)//8
    return dict(teacher_mode=TEACHERS[i],projection=i>0,replay=i==7)


def projected(features,refs):
    # Score each of the three candidates against PDV4. The masked reference
    # uses neither endpoint involved in the comparison.
    delta=features[:,1:]-features[:,:1]
    excluded=F.normalize(refs[:,[2,1,1]]+refs[:,[3,3,2]],dim=-1)
    def score(r):
        return (delta*r).sum(-1).mean((2,3))
    return torch.stack((score(refs[:,1:2]),score(refs[:,:1]),score(excluded)),2)


class Assessor(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode=frozen.trunk(4)
        self.position=nn.Parameter(.01*torch.randn(1,1,6,192))
        self.ref=nn.Sequential(nn.Linear(384,320),nn.SiLU(),nn.Linear(320,640))
        self.token=nn.Sequential(nn.Linear(384,160),nn.SiLU())
        self.gate=nn.Linear(160,1)
        self.event=nn.Sequential(nn.Linear(4*160+9,256),nn.SiLU(),nn.Linear(256,16))
        self.pristine=nn.Linear(160,1)

    def forward(self,frames,features):
        b,c,s=frames.shape[:3]
        x=frames.flatten(0,2)
        z=self.encode(torch.cat((x,torch.diff(x,dim=-1,prepend=x[:,:,:1])),1))
        z=z.view(b,c,s,192)+self.position[:,:,:s]
        # Independent encoding: no other candidate can enter this waveform's reference.
        context=z.mean(2,True).expand_as(z)
        ref=F.normalize(self.ref(torch.cat((z,context),-1)).view(b,c,s,4,160),dim=-1)
        anchor=z[:,:1]
        v=self.token(torch.cat((z,z-anchor),-1))
        summary=(v*self.gate(v).softmax(2)).sum(2)
        score=projected(features,ref)
        code=torch.cat((summary.flatten(1),score.detach().flatten(1)),1)
        return dict(ref=ref,score=score,code=code,events=self.event(code),
                    clean=self.pristine(summary[:,1])[:,0])


class Proposal(nn.Module):
    """A protected PDV4 residual, conditioned on both original and reconstructed evidence."""
    def __init__(self):
        super().__init__()
        self.channel=Channel()
        self.scale=nn.Sequential(nn.Linear(649,96),nn.SiLU(),nn.Linear(96,2))
        self.outcome=nn.Sequential(nn.Linear(649+128+16,192),nn.SiLU(),nn.Linear(192,4))

    def forward(self,y,a,detail,code):
        u=a/rms(a)
        obs=aligned_difference(u,y/rms(y),-24)
        weights=self.scale(code).sigmoid()
        difference=obs+weights[:,:1]*(detail-a)/rms(a)
        candidate,h,level=self.channel(a,u,difference)
        wave=a+weights[:,1:]*(candidate-a)
        # Neither a training-only simulator quantity nor a classifier enters these logits.
        evt=self.outcome(torch.cat((code,h.detach(),level.detach()),1))
        return wave,level,evt


class Editor(nn.Module):
    def __init__(self):
        super().__init__()
        self.assessor=Assessor()
        self.proposal=Proposal()

    def forward(self,inputs,features,y,a,detail):
        out=self.assessor(inputs,features)
        wave,level,evt=self.proposal(y,a,detail,out["code"].detach())
        return wave,dict(out,level=level,extra=evt)


def marginals(events):
    state=torch.arange(16,device=events.device)
    bits=(state[:,None]>>torch.arange(4,device=events.device))&1
    return events.softmax(1)@bits.to(events.dtype)


def values(out):
    score=out["score"]
    hit=marginals(out["events"])
    delta=hit[:,1:]-hit[:,:1]
    active=out["clean"]<0
    # Signed advantages relative to the same base; zero always selects PDV4.
    _,fix,harm,_=out["extra"].softmax(1).unbind(1)
    improve=fix-harm
    plus=torch.where(active,improve,torch.zeros_like(improve))
    # Protect an independent reference from the anchor and the proposed endpoint.
    protected=torch.where(active[:,None]&(score[:,:,2]>0),delta,torch.zeros_like(delta))
    empty=torch.zeros_like(plus)
    def append(z,fifth):
        return torch.cat((z,fifth[:,None]),1)
    blank=torch.zeros_like(delta)
    return torch.stack((append(score[:,:,0],empty),append(score[:,:,1],empty),
                        append(score[:,:,2],empty),append(delta,empty),
                        append(blank,torch.ones_like(plus)),append(blank,plus),
                        append(protected,empty),append(protected,plus)),2)


def select(key,v):
    score,idx=v[:,:,ARMS.index(key)%8].max(1)
    return torch.where(score>0,idx+1,0)


def choose(key,a,waves,v):
    idx=select(key,v)
    chosen=waves[torch.arange(len(a),device=a.device),(idx-1).clamp_min(0)]
    return torch.where(idx[:,None]>0,chosen,a),idx[:,None].float()


class Recovery(nn.Module):
    def __init__(self,key,n,parent=None):
        super().__init__()
        first(key)
        self.key=key
        self.parent=frozen.Recovery(PARENT,n) if parent is None else parent
        self.parent.eval().requires_grad_(False)
        self.editor=Editor()

    @torch.no_grad()
    def original(self,y,a):
        waves=self.parent.parent.editor.synthesis(y,a)[0]
        inputs=self.parent.encode(a,waves)
        previous=self.parent.editor(inputs)
        return waves,inputs,previous["features"],previous["reference"]

    @torch.no_grad()
    def proposals(self,y):
        a=self.parent.parent.parent(y)
        waves,x,f,_=self.original(y,a)
        new,out=self.editor(x,f,y,a,waves[:,2])
        return a,torch.cat((waves,new[:,None]),1),values(out)

    def forward(self,y):
        return choose(self.key,*self.proposals(y))[0]
