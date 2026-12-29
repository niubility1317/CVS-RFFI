"""Receiver omission only for the new PAGR field. The inherited networks remain fixed."""
import torch
from torch.nn import functional as F

from common import (BASE, BATCHES, CYCLE, N, RUN, RXOUT, RX_SOURCE, RX_ARMS, SIDE, VIEWS, check,
                    read, reader_api, save)
from inherited import PARENTS, foundation, rms
from periodic import Field, real_gain, stages

ROOT=BASE/SIDE
ARMS=RX_ARMS
FITS=ARMS[:6]
FOLDS=FITS[1:]
COMBINATIONS=ARMS[6:]
RECEIVERS=(1,3,4,6,8) if SIDE=="wisig" else (0,1,2,3,4)
A=4+len(ARMS)


def omitted(arm):
    check(arm in FITS,"not a field")
    return None if arm=="FULL" else FOLDS.index(arm)


def members(arm):
    check(arm in ARMS,"unknown output")
    return (arm,) if arm in FITS else FOLDS


def combine(z,stack):
    """Delete-one dispersion of the five complex increments. Never pool packets."""
    center=stack.mean(1)
    power=center.abs().square()
    spread=.8*(stack-center[:,None]).abs().square().sum(1)
    floor=1.e-9*rms(z).square()
    def pool(x):
        return F.avg_pool1d(x[:,None],33,stride=1,padding=16,count_include_pad=False)[:,0]
    def attenuate(a,b):
        return center*(a/(a+b+floor))
    global_edit=attenuate(power.mean(1,True),spread.mean(1,True))
    local_edit=attenuate(pool(power),pool(spread))
    return dict(MEAN=center,GLOBAL=global_edit,LOCAL=local_edit,GAIN=real_gain(z,local_edit))


def outputs():
    return {a:(lambda x,p,j=i:torch.full((len(x),),j,dtype=torch.long,device=x.device))
            for i,a in enumerate(ARMS,4)}


class Portfolio:
    def __init__(self,api,base,fields):
        self.api,self.base,self.fields=api,base,fields

    def rows(self,parts,arms):
        needed={k for a in arms for k in members(a)}
        deltas={k:self.fields[k](parts) for k in FITS if k in needed}
        if any(a in COMBINATIONS for a in arms):
            deltas.update(combine(parts[-1],torch.stack([deltas[k] for k in FOLDS],1)))
        return [parts[-1]+deltas[a] for a in arms]

    def single(self,arm,y):
        check(arm in ARMS and y.ndim==2 and y.size(1)==N[SIDE] and y.dtype==torch.complex64,
              "bad input or arm")
        return self.rows(stages(self.api,self.base,y),(arm,))[0]

    def __call__(self,y):
        parts=stages(self.api,self.base,y)
        z=parts[-1]
        waves=self.rows(parts,ARMS)
        return torch.stack((z,y,parts[3],parts[4],*waves),1),z,None


def check_state(d,arm):
    check(RXOUT and (d["run"],d["side"],d["cycle"],d["parent"],d["arm"],d["step"])==
          (RX_SOURCE,SIDE,CYCLE,str(PARENTS[SIDE]/"final.pt"),arm,6*BATCHES[SIDE]),"invalid field source")
    check(tuple(d["fields"])==members(arm),"wrong ensemble members")
    for k in members(arm):
        skipped=omitted(k)
        counts=d["physical_counts"][k]
        expected=[0 if j==skipped else BATCHES[SIDE]*8*6 for j in range(5)]
        check(counts==expected,"invalid receiver exposure")


def load(api,arms=ARMS):
    fields={}
    for a in arms:
        cfg=read(ROOT/a/"frozen.json")
        check(cfg["query_reads"]==cfg["source"]["u_tx_reads"]==0 and cfg["source"]["arm"]==a,
              "wrong frozen field")
        d=torch.load(ROOT/a/"teacher.pt",map_location="cpu",weights_only=True)
        check_state(d,a)
        for k,state in d["fields"].items():
            if k not in fields:
                net=Field("PEER")
                net.load_state_dict(state,strict=True)
                fields[k]=net.cuda().eval().requires_grad_(False)
    return Portfolio(api,foundation(SIDE,"cuda"),fields)


def deploy(arm):
    port=load(reader_api(SIDE),(arm,))
    @torch.no_grad()
    def restore(y):
        return port.single(arm,y)
    return restore


def omission_summary(results,stats):
    n=stats["FULL"]["clean"]["n"]//5
    rows=[]
    for i,a in enumerate(FOLDS):
        gains=[stats[a][v]["by_rx"][i] for v in VIEWS]
        held=sum(gains[1:])/(6*n)
        seen=(sum(results[a]["per_rx"])-held)/4
        check(abs(held-results[a]["per_rx"][i])<1.e-9,"held-out delta mismatch")
        rows.append(dict(arm=a,rx=RECEIVERS[i],n_per_view=n,net_by_view=gains,
                         held=held,seen=seen,full=results["FULL"]["per_rx"][i],clean=gains[0]/n))
    return dict(rows=rows,held=sum(r["held"] for r in rows)/5,
                seen=sum(r["seen"] for r in rows)/5,positive=sum(r["held"]>0 for r in rows))


def choose_receiver(results,stats):
    diag=omission_summary(results,stats)
    save(ROOT/"omission.json",dict(run=RUN,side=SIDE,**diag))
    # The five incomplete fields are matched diagnostics, not single-RX specialists to promote.
    eligible=[a for a in ("FULL",*COMBINATIONS) if results[a]["six"]>0
              and results[a]["clean"]>=-.005-1.e-9 and results[a]["worst_rx"]>=-.02
              and results[a]["open"]>=-.005]
    if diag["held"]<=0 or diag["positive"]<3 or not eligible:
        return "PARENT"
    return max(eligible,key=lambda a:results[a]["six"])
