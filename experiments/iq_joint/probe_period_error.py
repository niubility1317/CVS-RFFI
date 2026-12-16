"""Identify where clean-reference corrections help, only on the held source packets."""
import csv
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

from bindings import VIEWS
from coherent_consensus import phase_tie
from cycle_posterior import PERIOD
from export_long import held
from export_unified_g import native_model, policy
from iq_inverse import power
from probe_unified_g import source_reader


def partition(z,difference,missing):
    # Orthogonal projection onto repeated positions in a carrier-adjusted frame.
    n=z.size(1)
    p=PERIOD[n]
    length=n-missing
    idx=torch.arange(length,device=z.device)
    q,r=idx//p,idx%p
    a=z[:,:length]
    cross=(a[:,p:]*a[:,:-p].conj()).sum(1,True)
    angle=torch.atan2(cross.imag,cross.real)
    theta=angle*q
    rot=torch.complex(theta.cos(),theta.sin())
    gap=torch.zeros_like(difference)
    if missing:
        gap[:,length:]=difference[:,length:]
    base=difference[:,:length]*rot.conj()
    avg=base.new_zeros(len(z),p).index_add_(1,r,base)/torch.bincount(r,minlength=p)
    shared=F.pad(avg[:,r]*rot,(0,missing))
    local=difference-gap-shared
    torch.testing.assert_close(power(difference).mean(1),
                               sum(power(t).mean(1) for t in (shared,local,gap)),rtol=1.e-5,atol=1.e-7)
    return shared,local,gap


@torch.inference_mode()
def run(side,baseline,parent,refs,reader,stats,out):
    score=source_reader(side,reader,stats)
    y,trace=held(baseline,side)
    with np.load(refs/(side+"-ref.npz"),allow_pickle=False) as d:
        if str(d["side"])!=side:
            raise ValueError("Invalid source domain")
        x=torch.from_numpy(d["x"]).repeat(6,1)
        s=torch.from_numpy(d["s"])
    for col,w in ((11,s),(12,y-s)):
        torch.testing.assert_close(trace[...,col],power(w).reshape(len(y),-1,64).mean(2),rtol=2.e-5,atol=2.e-6)
    net=native_model(side,"PM0",parent).cuda()
    data=[net.represent(v.cuda()) for v in y.split(12)]
    a,terms,weights=[torch.cat(q).cpu() for q in zip(*data,strict=True)]
    z=net.apply_coef(a,terms,weights@net.coef.cpu())
    target=x if side=="wisig" else phase_tie(a,x,torch.zeros(len(x),1))[0]
    teacher=score(x)
    first=teacher.argmax(1)
    reference=score(z).argmax(1)==first
    missing=24 if side=="wisig" else 0
    shared,local,gap=partition(z,target-z,missing)
    width=power(target-z).mean(1)
    candidates={"PM0":z,"oracle_shared":z+shared,"oracle_local":z+local,
                "oracle_shared_half":z+.5*shared,"oracle_local_half":z+.5*local,
                "oracle_visible":z+shared+local,"oracle_all":target}
    if missing:
        candidates["oracle_gap"]=z+gap
        candidates["oracle_shared_gap"]=z+shared+gap
    mean,dev,tail=partition(z,z-a,missing)
    candidates["shared_change_only"]=a+mean+tail
    candidates["local_change_only"]=a+dev+tail
    with out.open("x",encoding="utf8",newline="") as f:
        w=csv.writer(f)
        w.writerow(["side","method","scene","n","agree","fixed","damaged","kl","mse","fraction_removed"])
        for key,pred in candidates.items():
            logits=score(pred)
            right=logits.argmax(1)==first
            kl=F.kl_div(logits.log_softmax(1),teacher.softmax(1),reduction="none").sum(1)
            err=power(pred-target).mean(1)
            for j,scene in enumerate((*VIEWS[1:],"six")):
                u=slice(50*j,50*j+50) if j<6 else slice(None)
                w.writerow([side,key,scene,len(right[u]),int(right[u].sum()),int((right&~reference)[u].sum()),
                            int((~right&reference)[u].sum()),float(kl[u].mean()),float(err[u].mean()),
                            1.-float(err[u].sum()/width[u].sum())])
            print(side,key,int(right.sum()),flush=True)


if __name__=="__main__":
    policy()
    run(sys.argv[1],*map(Path,sys.argv[2:]))
