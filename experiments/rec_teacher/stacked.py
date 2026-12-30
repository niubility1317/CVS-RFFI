"""Receiver-out stacking on the existing same-side PGT2 and PEER fields.

RX indices route source examples only. The deployed operator always uses FULL.
"""
import torch
from common import (PHYSICAL,ANCHOR,BASE,BATCHES,N,K,RUN,SIDE,STACK,STACK_ARMS,FIELD_RUN,RANKING,CYCLE,PROJECT,check,read)
from inherited import PARENTS,foundation
from periodic import Field,real_gain
from choice import (A,D,READER,Gate as BaseGate,wave_features,readout_features,select,targets)
from train import guidance

ARMS=STACK_ARMS
FOLDS=("XA","XB","XC","XD","XE")
ACTIONS=("PGT2","raw","half","real","PEER")
if PHYSICAL:
    from physics_bank import EXTRA, allowed, corrections
    ACTIONS=(*ACTIONS,*EXTRA)
UPDATE=PROJECT/"runs"/FIELD_RUN/SIDE
ROOT=BASE/SIDE
RADIOS=(1,3,4,6,8) if SIDE=="wisig" else (0,1,2,3,4)


def check_field(key,cfg,d):
    c=cfg["source"]
    excluded=FOLDS.index(key) if key in FOLDS else None
    counts=[0 if i==excluded else BATCHES[SIDE]*48 for i in range(5)]
    check(STACK and key in ("FULL",*FOLDS) and
          (d["run"],d["side"],d["cycle"],d["arm"],d["parent"],d["step"])==
          (FIELD_RUN,SIDE,8,key,str(PARENTS[SIDE]/"final.pt"),BATCHES[SIDE]*6)
          and tuple(d["fields"])==(key,) and d["physical_counts"][key]==counts
          and cfg["physical_counts"]==counts and tuple(c["receiver_order"])==RADIOS
          and c["excluded_rx"]==(None if excluded is None else RADIOS[excluded])
          and (c["run"],c["side"],c["arm"],c["reader"])==(FIELD_RUN,SIDE,key,READER)
          and cfg["query_reads"]==c["query_reads"]==c["u_tx_reads"]==0,"wrong field lineage")


def load_field(key):
    d=torch.load(UPDATE/key/"teacher.pt",map_location="cpu",weights_only=True)
    check_field(key,read(UPDATE/key/"frozen.json"),d)
    field=Field("PEER")
    field.load_state_dict(d["fields"][key],strict=True)
    return field.cuda().eval().requires_grad_(False)


def views(parts,delta):
    y,_,_,_,_,pg=parts
    extra=corrections(parts,delta) if PHYSICAL else ()
    return torch.stack((pg,y,pg+.5*delta,pg+real_gain(pg,delta),pg+delta,*extra),1)


def fold_edits(fields,parts,rx,block):
    # Each record uses the PEER that saw no packets from this acquisition RX in cycle 8.
    check(len(rx)==len(parts[0]) and rx.ndim==1 and rx.dtype==torch.long and
          rx.min()>=0 and rx.max()<len(FOLDS),"invalid receiver selection")
    output=torch.empty_like(parts[0])
    for i,key in enumerate(FOLDS):
        idx=torch.where(rx==i)[0]
        if not len(idx):
            continue
        for chunk in idx.split(block):
            ind=chunk.to(output.device)
            output[ind]=fields[key](tuple(v[ind] for v in parts))
    return output


class Portfolio:
    def __init__(self,api,use_reader=True,source=False):
        self.api=api
        self.base=foundation(SIDE,"cuda")
        self.update=load_field("FULL")
        self.folds={a:load_field(a) for a in FOLDS} if source else {}
        self.guide,self.exact=guidance(api,SIDE) if use_reader else (None,None)

    def parts(self,y):
        packet=self.api.gain.packet(self.base,y)
        full,v,q,_=packet
        tc=full-v[:,2]-v[:,3]
        obs=tc-v[:,1]
        return (y,obs-v[:,0],obs,tc,full,self.api.render(packet,self.base.adjust,self.base.recipe)),q

    def features(self,parts,q,delta,return_embedding=False):
        z=views(parts,delta)
        feat=wave_features(z,q)
        if self.guide is None:
            return z,feat,None
        logits,h=self.guide(z.flatten(0,1))
        p=logits.softmax(-1).reshape(len(z),A,K[SIDE])
        embedding=h.reshape(len(z),A,-1)
        result=(z,torch.cat((feat,readout_features(p,embedding)),-1),p)
        return (*result,embedding) if return_embedding else result

    @torch.no_grad()
    def __call__(self,y):
        parts,q=self.parts(y)
        return self.features(parts,q,self.update(parts))

    @torch.no_grad()
    def heldout(self,y,rx):
        parts,q=self.parts(y)
        return self.features(parts,q,fold_edits(self.folds,parts,rx,40))


@torch.no_grad()
def encode(port,cpu):
    block=160 if SIDE=="wisig" else 40
    a,b,c=[torch.cuda.Event(enable_timing=True) for _ in range(3)]
    a.record()
    y,x,inv,tx,rx=[v.cuda(non_blocking=True) for v in cpu[:5]]
    z=torch.cat((x[:,None],y[inv].reshape(40,3,-1)),1).flatten(0,1)
    b.record()
    chunks=[port.parts(y) for y in z.split(block)]
    parts=tuple(torch.cat(t) for t in zip(*(d[0] for d in chunks)))
    excluded=fold_edits(port.folds,parts,cpu[4].repeat_interleave(4),block)
    sets=[]
    for source in (False,True):
        rows=[]
        for i,(part,q) in enumerate(chunks):
            delta=excluded[i*block:(i+1)*block] if source else port.update(part)
            rows.append(port.features(part,q,delta)[1:])
        feat,p=[torch.cat(v) for v in zip(*rows)]
        sets.append((feat,*targets(p,tx,rx)))
    combined=[torch.stack(t,1) for t in zip(*sets)]
    c.record()
    data=[v.cpu() for v in combined]
    return data,(a.elapsed_time(b)*.001,b.elapsed_time(c)*.001)


class Gate(BaseGate):
    def __init__(self,arm):
        check(arm in ARMS,"unknown stacked selector")
        if RANKING:
            super().__init__("WAVE" if arm=="WAVE" else "SOFT")
        else:
            super().__init__({"INSIDE":"SOFT","OUT":"SOFT","LABEL":"SOFT"}.get(arm,arm))
        self.variant=arm

    def forward(self,x,p):
        if not PHYSICAL:
            return super().forward(x,p)
        subset=allowed(self.variant)
        scores=self.logits(x[:,subset])[0,:,:,0]
        return torch.as_tensor(subset,device=x.device)[scores.argmax(1)]

    def loss(self,x,aux,weights,rx):
        if RANKING:
            from feature_ranking import pair_loss
            scores=self.logits(x)[0,:,:,0]
            if ANCHOR:
                from anchor import ranking_loss
                if PHYSICAL:
                    use=allowed(self.variant)
                    method="STABLE" if self.variant in ("SAFE","WAVE") else "RANK"
                    return ranking_loss(method,scores[:,use],aux[:,use],weights)
                return ranking_loss(self.variant,scores,aux,weights)
            if self.variant=="BCE":
                error=torch.nn.functional.binary_cross_entropy_with_logits(scores,aux[:,:,0],reduction="none")
                return (error.mean(1)*weights).sum()/weights.sum()
            return pair_loss(self.variant,scores,aux,weights)
        i=0 if self.variant=="INSIDE" else 1
        w=weights[:,i]
        if self.variant=="LABEL":
            w=(w==1.).float()
        return super().loss(x[:,i],aux[:,i],w,rx[:,i])


def load_gate(arm):
    d=torch.load(ROOT/arm/"teacher.pt",map_location="cpu",weights_only=True)
    f=read(ROOT/arm/"frozen.json")
    check(STACK and (d["run"],d["side"],d["arm"],tuple(d["actions"]),d["update"])==
          (RUN,SIDE,arm,ACTIONS,str(UPDATE)) and f["query_reads"]==0 and f["cycle"]==CYCLE
          and f["step"]==6*BATCHES[SIDE],"invalid gate or source")
    net=Gate(arm)
    net.load_state_dict(d["gate"],strict=True)
    return net.cuda().eval().requires_grad_(False)


def choose_transfer(full,held):
    def good(v):
        if ANCHOR and (v["open"]<0 or v["proxy_auc"]<0 or v["proxy_oscr"]<0):
            return False
        return v["six"]>(1.e-10 if ANCHOR else 0) and v["worst_rx"]>=-.02 and v["clean"]>=-.005-1.e-9 and v["open"]>=-.005
    eligible=[a for a in ARMS if good(full[a]) and good(held[a])]
    return max(eligible,key=lambda a:min(full[a]["six"],held[a]["six"])) if eligible else "PARENT"


def deploy(arm):
    from common import reader_api
    gate=load_gate(arm)
    port=Portfolio(reader_api(SIDE),not gate.wave)
    @torch.no_grad()
    def restore(y):
        check(y.ndim==2 and y.shape[1]==N[SIDE] and y.dtype==torch.complex64,"wrong aperture")
        waves,x,p=port(y)
        return select(waves,gate(x,p))
    return restore
