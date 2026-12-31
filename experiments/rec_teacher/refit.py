"""Source-only renewal of each matched PEER field. Never use an acquisition ID at inference."""
import torch
from torch import nn
from common import BASE,BATCHES,CYCLE,FIELD_RUN,N,REFIT,RUN,SIDE,STACK_ARMS,check,read,reader_api
from consensus import real_gain
from inherited import PARENTS,foundation,rms
from periodic import Field,stages
from stacked import FOLDS,RADIOS,load_field

ARMS=STACK_ARMS
FITS=("FULL",*FOLDS)
ROOT=BASE/SIDE
A=8
ORDER=(4,5,2,3,6,7)


def outputs():
    return {a:(lambda x,p,j=j:torch.full((len(x),),j,dtype=torch.long,device=x.device))
            for a,j in zip(ARMS,ORDER)}


def risk_features(parts,delta):
    # No class logits. A record contributes only to its own risk prediction.
    z=parts[-1]
    s=rms(z)
    others=(parts[0]/rms(parts[0]),parts[2]/s,parts[3]/s,parts[4]/s,delta/s)
    u=z/s
    rows=[]
    for a in others:
        cross=(a*u.conj()).mean(1)
        rows.extend((cross.real,cross.imag,rms(a-u).flatten(),a.abs().std(1),a.abs().amax(1)))
    rows.extend((rms(delta).flatten()/s.flatten(),u.abs().std(1),
                 torch.fft.fft(u,norm="ortho").abs().std(1)))
    return torch.stack(rows,1).asinh()


class Renew(nn.Module):
    def __init__(self,field):
        super().__init__()
        self.field=field
        self.risk=nn.Sequential(nn.Linear(28,96),nn.SiLU(),nn.Linear(96,64),nn.SiLU(),nn.Linear(64,2))
        nn.init.zeros_(self.risk[-1].weight)
        nn.init.zeros_(self.risk[-1].bias)

    def forward(self,parts):
        delta=self.field(parts)
        return delta,self.risk(risk_features(parts,delta.detach()))


def exposures(key):
    skip=FOLDS.index(key) if key in FOLDS else None
    return [0 if k==skip else BATCHES[SIDE]*48 for k in range(5)]


def lineage(key,d,f,expected_run=RUN,expected_cycle=CYCLE):
    c=f["source"]
    identity=(expected_run,SIDE,key,expected_cycle,FIELD_RUN,str(PARENTS[SIDE]/"final.pt"))
    check(REFIT and key in FITS and tuple(d[k] for k in ("run","side","arm","cycle","field_run","parent"))==identity
          and tuple(c[k] for k in ("run","side","arm","cycle","field_run","parent"))==identity
          and c["u_tx_reads"]==c["query_reads"]==f["query_reads"]==0
          and c["excluded_rx"]==(None if key=="FULL" else RADIOS[FOLDS.index(key)])
          and d["counts"]==f["counts"]==exposures(key)
          and d["step"]==f["step"]==BATCHES[SIDE]*6,"invalid PEER renewal")


def read_model(key,root=ROOT,expected_run=RUN,expected_cycle=CYCLE):
    d=torch.load(root/key/"teacher.pt",map_location="cpu",weights_only=True)
    lineage(key,d,read(root/key/"frozen.json"),expected_run,expected_cycle)
    model=Renew(Field("PEER"))
    model.load_state_dict(d["net"],strict=True)
    return model.cuda().eval().requires_grad_(False)


def mix(z,d,a):
    scale,benefit=a.sigmoid().unbind(1)
    return (z+.5*d,z+real_gain(z,d),z+d,z+scale[:,None]*d,
            z+(scale*(2*benefit-1).relu())[:,None]*d)


class Portfolio:
    def __init__(self,api,base,old,new):
        self.api,self.base,self.old,self.new=api,base,old,new

    @torch.no_grad()
    def panels(self,y,key):
        parts=stages(self.api,self.base,y)
        z=parts[-1]
        d,a=self.new[key](parts)
        half,real,full,scaled,guard=mix(z,d,a)
        return torch.stack((z,y,half,real,z+self.old[key](parts),full,scaled,guard),1)

    def __call__(self,y):
        bank=self.panels(y,"FULL")
        return bank,bank[:,0],None

    def heldout(self,y,rx):
        check(len(rx)==len(y) and rx.ndim==1 and rx.min()>=0 and rx.max()<5,"wrong fold")
        bank=y.new_empty((len(y),A,y.size(1)))
        for k,key in enumerate(FOLDS):
            ix=torch.where(rx==k)[0].to(y.device)
            if len(ix):
                bank[ix]=self.panels(y[ix],key)
        return bank,bank[:,0],None

    @torch.no_grad()
    def single(self,arm,y):
        check(arm in ARMS and y.ndim==2 and y.shape[1]==N[SIDE] and y.dtype==torch.complex64,"wrong IQ")
        parts=stages(self.api,self.base,y)
        z=parts[-1]
        if arm=="PRIOR":
            return z+self.old["FULL"](parts)
        d,a=self.new["FULL"](parts)
        if arm in ("RENEW","METRIC"):
            return z+d
        if arm=="HALF":
            return z+.5*d
        if arm=="REAL":
            return z+real_gain(z,d)
        scale,benefit=a.sigmoid().unbind(1)
        if arm=="GUARD":
            scale=scale*(2*benefit-1).relu()
        return z+scale[:,None]*d


def load(api,source=False):
    keys=FITS if source else ("FULL",)
    return Portfolio(api,foundation(SIDE,"cuda"),{k:load_field(k) for k in keys},
                     {k:read_model(k) for k in keys})


def deploy(arm):
    check(arm in ARMS,"unknown readout")
    api=reader_api(SIDE)
    old={"FULL":load_field("FULL")} if arm=="PRIOR" else {}
    new={} if old else {"FULL":read_model("FULL")}
    port=Portfolio(api,foundation(SIDE,"cuda"),old,new)
    return lambda y:port.single(arm,y)


@torch.no_grad()
def support_rows(port,raw,tx,rx,step):
    import numpy as np
    from train import tensor
    classes=sorted(set(tx.tolist()))
    panels=[]
    for key,r in zip(FOLDS,RADIOS):
        idx=np.concatenate([np.flatnonzero((tx==c)&(rx!=r))[:5] for c in classes])
        check(len(idx)==5*len(classes) and not np.any(rx[idx]==r),"bad V enrollment")
        y=tensor(raw[idx]).cuda()
        waves=torch.cat([port.panels(x,key) for x in y.split(step)])
        feats=torch.cat([port.exact(x)[1] for x in waves.flatten(0,1).split(160 if SIDE=="wisig" else 64)])
        panels.append((torch.tensor(idx.tolist(),dtype=torch.long,device=y.device),feats.reshape(len(idx),waves.size(1),-1)))
    return panels
