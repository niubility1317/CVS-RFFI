"""Cross-receiver validation of the entire newly learned policy. Fixed PGT2 inputs only."""
import torch
from torch import nn
from torch.nn import functional as F

from common import (RELIABLE, BASE,BATCHES,CROSSFIT,CYCLE,K,N,RUN,SIDE,STACK_ARMS,check,read,reader_api)
from choice import A,D as BASE_DIM,W,READER,readout_features,select,targets,wave_features
from consensus import limit
from feature_ranking import pair_loss
from inherited import PARENTS,foundation,rms
from physics_bank import corrections
from stacked import Portfolio as Prior
from train import guidance

from reliable import evidence, EXTRA, risk as reliable_risk
D=BASE_DIM+EXTRA if RELIABLE else BASE_DIM
ARMS=STACK_ARMS
ACTIONS=("PGT2","raw","half","real","full","extend","TC1","CG","repeat")
ROOT=BASE/SIDE
UPDATE=PARENTS[SIDE]/"final.pt"


class Portfolio(Prior):
    def __init__(self,api,use_reader=True,source=False):
        self.api=api
        self.base=foundation(SIDE,"cuda")
        self.update=nn.Identity()
        self.guide,self.exact=guidance(api,SIDE) if use_reader else (None,None)

    @torch.no_grad()
    def extract(self,y,return_embedding=False):
        parts,q=self.parts(y)
        _,_,_,tc,full,z=parts
        back=full-z
        cg,real,repeat,_=corrections(parts,back)
        extend=z+limit(-.6*back,rms(z),.085)
        waves=torch.stack((z,y,z+.5*back,real,full,extend,tc,cg,repeat),1)
        x=wave_features(waves,q)
        if self.guide is None:
            return waves,x,None
        logits,h=self.exact(waves.flatten(0,1))
        p=logits.softmax(-1).reshape(len(y),A,K[SIDE])
        h=h.reshape(len(y),A,-1)
        extra=(evidence(p,h,waves),) if RELIABLE else ()
        result=waves,torch.cat((x,readout_features(p,h),*extra),2),p
        return (*result,h) if return_embedding else result

    def __call__(self,y):
        return self.extract(y)

    def heldout(self,y,rx):
        # Identical input bank. Only the source-validation policy is different.
        return self.extract(y)


def labels_for(p,h,tx,rx):
    ref,weights,groups=targets(p,tx,rx)
    unit=F.normalize(h.float(),dim=-1).reshape(len(tx),4,A,-1)
    clean=unit[:,0,1]
    dist=(1-(unit*clean[:,None,None]).sum(-1)).clamp(0,2)
    spread=(unit-unit[:,1:].mean(1,keepdim=True)).square().sum(-1)*.5
    val=torch.stack((ref[:,:,0],dist.flatten(0,1),spread.flatten(0,1)),2)
    return val,weights,groups


@torch.no_grad()
def encode(port,cpu):
    a,b,c=[torch.cuda.Event(enable_timing=True) for _ in range(3)]
    a.record()
    y,x,inv,tx,rx=[t.cuda(non_blocking=True) for t in cpu[:5]]
    z=torch.cat((x[:,None],y[inv].reshape(40,3,-1)),1).flatten(0,1)
    b.record()
    rows=[port.extract(t,True)[1:] for t in z.split(160 if SIDE=="wisig" else 40)]
    feat,p,h=[torch.cat(t) for t in zip(*rows)]
    data=(feat,*labels_for(p,h,tx,rx))
    c.record()
    return [r.cpu() for r in data],(a.elapsed_time(b)*.001,b.elapsed_time(c)*.001)


class Policy(nn.Module):
    def __init__(self,arm):
        super().__init__()
        self.width=W if arm=="WAVE" else BASE_DIM if arm=="STABLE" else D
        self.context=arm!="POINT"
        self.project=nn.Sequential(nn.Linear(self.width,96),nn.SiLU(),nn.Linear(96,64),nn.SiLU())
        self.value=nn.Sequential(nn.Linear(192 if self.context else 64,64),nn.SiLU(),nn.Linear(64,1))

    def forward(self,x):
        v=self.project(x[:,:,:self.width])
        if self.context:
            v=torch.cat((v,v.mean(1,keepdim=True).expand_as(v),v[:,:1].expand_as(v)),2)
        return self.value(v).squeeze(-1)


def risk(arm,scores,aux,w):
    if RELIABLE:
        return reliable_risk(arm,scores,aux,w)
    good,dist,spread=aux.unbind(-1)
    score=pair_loss("RANK",scores,aux[:,:,:2],w)
    if arm=="PROTECT":
        delta=good-good[:,:1]
        cost=F.softplus(-delta.sign()*(scores-scores[:,:1]))
        mass=w[:,None]*delta.abs()*(1.+.5*(delta<0).float())
        score=score+.5*(cost*mass).sum()/mass.sum().clamp_min(1.e-6)
    elif arm in ("FINGER","STABLE","WAVE"):
        proxy=dist if arm=="FINGER" else dist+.5*spread
        score=score+.5*pair_loss("FEATURE",scores,torch.stack((good,proxy),2),w)
    return score


class Gate(nn.Module):
    def __init__(self,arm):
        super().__init__()
        check(CROSSFIT and arm in ARMS,"invalid crossfit arm")
        self.variant=arm
        self.wave=arm=="WAVE"
        from copy import deepcopy
        full=Policy(arm)
        self.nets=nn.ModuleList([full]+[deepcopy(full) for _ in range(5)])
        self.register_buffer("exposure",torch.zeros((6,5),dtype=torch.long))

    def loss(self,x,aux,w,rx):
        counts=torch.bincount(rx,minlength=5)
        self.exposure[0].add_(counts)
        loss=risk(self.variant,self.nets[0](x),aux,w)
        for j,net in enumerate(self.nets[1:]):
            use=rx!=j
            self.exposure[j+1].add_(torch.bincount(rx[use],minlength=5))
            loss=loss+risk(self.variant,net(x[use]),aux[use],w[use])
        return loss

    def forward(self,x,p):
        return self.nets[0](x).argmax(1)

    def fold_actions(self,x):
        return torch.stack([net(x).argmax(1) for net in self.nets[1:]],1)

    def excluded(self,x,rx):
        check(rx.ndim==1 and len(rx)==len(x) and (rx>=0).all() and (rx<5).all(),"bad fold")
        return self.fold_actions(x).gather(1,rx[:,None]).flatten()

    def verify_exposure(self):
        expected=torch.full_like(self.exposure,6*BATCHES[SIDE]*32)
        expected[1:].fill_diagonal_(0)
        check(torch.equal(self.exposure,expected),"excluded RX exposure")
        return self.exposure.cpu().tolist()


def load_gate(arm):
    root=ROOT/arm
    d=torch.load(root/"teacher.pt",map_location="cpu",weights_only=True)
    f=read(root/"frozen.json")
    c=f["source"]
    check(CROSSFIT and (d["side"],d["run"],d["arm"],d["update"],tuple(d["actions"]))==
          (SIDE,RUN,arm,str(UPDATE),ACTIONS) and c["parent"]==str(UPDATE)
          and c["run"]==RUN and c["side"]==SIDE and c["arm"]==arm and c["reader"]==READER
          and c["u_tx_reads"]==c["query_reads"]==f["query_reads"]==0 and
          f["cycle"]==CYCLE and f["step"]==6*BATCHES[SIDE],"invalid crossfit lineage")
    g=Gate(arm)
    g.load_state_dict(d["gate"],strict=True)
    check(g.verify_exposure()==c["exposure"],"exposure mismatch")
    return g.cuda().eval().requires_grad_(False)


def deploy(arm):
    g=load_gate(arm)
    g.nets=nn.ModuleList([g.nets[0]])
    port=Portfolio(reader_api(SIDE),not g.wave)
    @torch.no_grad()
    def restore(y):
        check(y.ndim==2 and y.shape[1]==N[SIDE] and y.dtype==torch.complex64,"bad IQ")
        z,x,p=port(y)
        return select(z,g(x,p))
    return restore
