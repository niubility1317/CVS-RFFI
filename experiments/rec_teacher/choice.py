"""Keep PGT2 and its source-selected update frozen. A decision uses only one packet."""
import torch
from torch import nn
from torch.nn import functional as F

from common import (CROSSFIT, PHYSICAL, BASE, CHOICE, RUN, SIDE, PROJECT, INHERITED_RUN, BATCHES,
                    N, K, SEEDS, check, read)
from inherited import PARENTS, foundation, load_recovery, rms
from train import guidance

ARMS = ("WAVE","SOFT","PAIR","GUARD","DRO","FOLD")
ACTIONS = ("PGT2","raw","TC1","unit","ALL")
A = 9 if PHYSICAL or CROSSFIT else len(ACTIONS)
W = A+11+8
D = W+12
READER = SEEDS[0] if SIDE=="wisig" else SEEDS[1]
UPDATE = PROJECT/"runs"/INHERITED_RUN/SIDE/"ALL"
ROOT = BASE/SIDE


def provenance(frozen):
    c = frozen["source"]
    bank = PROJECT/"runs"/f"20261228-phase1-pagr-response-{SIDE}-m6-r01"/"cycle3"/SIDE
    check(CHOICE and (c["run"],c["side"],c["arm"],c["bank"],c["parent"],c["reader"]) ==
          (INHERITED_RUN,SIDE,"ALL",str(bank),str(PARENTS[SIDE]/"final.pt"),READER)
          and frozen["cycle"]==c["cycle"]==3 and frozen["step"]==6*BATCHES[SIDE]
          and frozen["query_reads"]==c["query_reads"]==c["u_tx_reads"]==0,"wrong ALL lineage")


class Portfolio:
    def __init__(self,api,use_reader=True):
        provenance(read(UPDATE/"frozen.json"))
        self.api=api
        self.base=foundation(SIDE,"cuda")
        self.update=load_recovery(UPDATE/"teacher.pt",api,SIDE,"cuda")
        check(self.update.arm=="ALL","wrong update")
        self.guide,self.exact=guidance(api,SIDE) if use_reader else (None,None)

    @torch.no_grad()
    def __call__(self,y):
        parts=self.api.gain.packet(self.base,y)
        pg=self.api.render(parts,self.base.adjust,self.base.recipe)
        out,vec,q,_=parts
        tc=out-vec[:,2]-vec[:,3]
        waves=torch.stack((pg,y,tc,out,self.update(y)),1)
        features=wave_features(waves,q)
        if self.guide is None:
            return waves,features,None
        logits,h=self.guide(waves.flatten(0,1))
        p=logits.softmax(-1).reshape(len(y),A,K[SIDE])
        feat=readout_features(p,h.reshape(len(y),A,-1))
        return waves,torch.cat((features,feat),-1),p


def wave_features(z,q):
    u=z/rms(z)
    mag=u.abs()
    power=torch.fft.fft(u,norm="ortho").abs().square()
    def compare(i):
        ref=u[:,i:i+1]
        return (u*ref.conj()).mean(-1).abs(),(u-ref).abs().square().mean(-1)
    values=torch.stack((rms(z).squeeze(-1).log(),mag.amax(-1).log1p(),mag.std(-1),
                        power.std(-1).log1p(),*compare(0),*compare(1)),-1)
    action=torch.eye(A,device=z.device).expand(len(z),-1,-1)
    return torch.cat((action,q[:,None,-11:].expand(-1,A,-1),values),-1)


def readout_features(p,h):
    top=p.topk(2,dim=-1).values
    gap=top[:,:,0]-top[:,:,1]
    entropy=-(p*p.clamp_min(1e-8).log()).sum(-1)
    pred=p.argmax(-1)
    ballot=pred[:,:5] if PHYSICAL else pred
    votes=(pred[:,:,None]==ballot[:,None,:]).float().mean(-1)
    def compare(i):
        ref=p[:,i:i+1]
        return ((p*ref).sum(-1), (pred==pred[:,i:i+1]).float(),
                F.cosine_similarity(h,h[:,i:i+1],dim=-1),gap-gap[:,i:i+1])
    return torch.stack((top[:,:,0],gap,entropy,votes,*compare(0),*compare(1)),-1)


def targets(p,tx,rx):
    # Order for each physical packet is clean followed by the three replay observations.
    check(p.shape==(len(tx)*4,A,K[SIDE]),"incorrect source layout")
    soft=p[::4,1]
    target=torch.where((tx>=0)[:,None],F.one_hot(tx.clamp_min(0),K[SIDE]).float(),soft)
    winner=p.argmax(-1)
    good=target.repeat_interleave(4,0).gather(1,winner)
    change=(winner!=winner[:,:1]).float()
    win=change*good
    harm=change*good[:,:1]
    weights=torch.where(tx>=0,1.,1./9).repeat_interleave(4)
    aux=torch.stack((good,win,harm,change),-1)
    return aux,weights,rx.repeat_interleave(4)


def network(wave,paired):
    return nn.Sequential(nn.Linear(W if wave else D,96),nn.SiLU(),nn.Linear(96,64),
                         nn.SiLU(),nn.Linear(64,3 if paired else 1))


class Gate(nn.Module):
    def __init__(self,arm):
        super().__init__()
        check(arm in ARMS,"invalid gate")
        self.arm=arm
        self.wave=arm=="WAVE"
        self.paired=arm not in ("WAVE","SOFT")
        self.nets=nn.ModuleList(network(self.wave,self.paired)
                                for _ in range(5 if arm=="FOLD" else 1))

    def logits(self,x):
        return torch.stack([net(x[:,:,:W] if self.wave else x) for net in self.nets])

    def loss(self,x,aux,weights,rx):
        logits=self.logits(x)
        good,win,harm,change=aux.unbind(-1)
        if self.paired:
            labels=torch.stack((win,harm,(1-win-harm).clamp_min(0)),-1)
            row=-(logits.log_softmax(-1)*labels).sum(-1)
            mask=weights[:,None]*change
        else:
            row=F.binary_cross_entropy_with_logits(logits.squeeze(-1),good[None],reduction="none")
            mask=weights[:,None].expand_as(good)
        def mean(m):
            return (row*m).sum((1,2))/m.sum((-1,-2)).clamp_min(1e-6)
        if self.arm in ("FOLD","DRO"):
            groups=F.one_hot(rx,5).T[:,:,None].float()
            if self.arm=="FOLD":
                return mean((1-groups)*mask).sum()
            risk=mean(groups*mask)
            return .5*mean(mask)[0]+.5*torch.logsumexp(8*risk,0)/8
        return mean(mask)[0]

    def forward(self,x,p):
        logits=self.logits(x)
        if not self.paired:
            return logits[0,:,:,0].argmax(1)
        probs=logits.softmax(-1)
        value=probs[:,:,:,0]-(1.5 if self.arm=="GUARD" else 1.)*probs[:,:,:,1]
        score=value.mean(0)
        if self.arm=="FOLD":
            score=score-value.std(0,unbiased=False)
        # The parent is first. Ties and nonpositive benefit keep the original IQ.
        pred=p.argmax(-1)
        return score.masked_fill(pred==pred[:,:1],0.).argmax(1)


def load_gate(arm):
    folder=ROOT/arm
    d=read(folder/"frozen.json")
    state=torch.load(folder/"teacher.pt",map_location="cpu",weights_only=True)
    check((state["run"],state["side"],state["arm"],state["update"],tuple(state["actions"]))==
          (RUN,SIDE,arm,str(UPDATE),ACTIONS) and d["step"]==6*BATCHES[SIDE]
          and d["source"]["side"]==SIDE and d["query_reads"]==0,"wrong gate")
    gate=Gate(arm)
    gate.load_state_dict(state["gate"],strict=True)
    return gate.cuda().eval().requires_grad_(False)


def select(waves,idx):
    return waves[torch.arange(len(waves),device=waves.device),idx]


def deploy(arm):
    from common import reader_api
    gate=load_gate(arm)
    portfolio=Portfolio(reader_api(SIDE),not gate.wave)
    @torch.no_grad()
    def restore(y):
        check(y.ndim==2 and y.shape[1]==N[SIDE] and y.dtype==torch.complex64,"bad IQ")
        waves,x,p=portfolio(y)
        return select(waves,gate(x,p))
    return restore
