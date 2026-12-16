"""Fixed source diagnostic with frozen per-side readers and no identity labels."""
from pathlib import Path
import csv
import sys
import torch
from torch.nn import functional as F
from export_long import held
from export_unified_g import native_model,policy
from coherent_consensus import interpolate
from probe_unified_g import source_reader
from bindings import VIEWS
import numpy as np
from iq_inverse import power
from cycle_posterior_run import phase_match


@torch.inference_mode()
def check(side,base,old,cp,wc,refs,reader,stats,file):
    read=source_reader(side,reader,stats)
    a=native_model(side,"O7",old).cuda()
    b=native_model(side,"CP3",cp).cuda()
    c=native_model(side,"WC3",wc).cuda()
    y,tags=held(base,side)
    with np.load(refs/(side+"-ref.npz"),allow_pickle=False) as d:
        if str(d["side"])!=side:
            raise ValueError("Wrong source")
        x=torch.from_numpy(d["x"])
        s=torch.from_numpy(d["s"])
    for col,w in ((11,s),(12,y-s)):
        torch.testing.assert_close(tags[...,col],power(w).view(len(w),-1,64).mean(2),rtol=2.e-5,atol=2.e-6)
    clean=x.repeat(7,1)
    teacher=read(clean)
    bank={}
    for v in torch.cat((x,y)).split(12):
        v=v.cuda()
        p=a(v)
        q,_,logits,_=b(v,aux=True)
        r=c(v)
        batch={"O7":p,"CP3":q,"WC3":r}
        for method in ("raw","scalar","ramp","three","pair","coupled"):
            batch[method]=interpolate(p,q,r,logits,method)
        for k,w in batch.items():
            bank.setdefault(k,[]).append(w.cpu())
    with file.open("x",encoding="utf8",newline="") as stream:
        writer=csv.writer(stream)
        writer.writerow(["side","method","scene","n","same","kl","phase_mse","mse"])
        for k,items in bank.items():
            z=torch.cat(items)
            pred=read(z)
            right=pred.argmax(1)==teacher.argmax(1)
            loss=F.kl_div(pred.log_softmax(1),teacher.softmax(1),reduction="none").sum(1)
            shape=power(z-phase_match(clean,z)).mean(1)
            err=power(z-clean).mean(1)
            for i,scene in enumerate((*VIEWS,"six")):
                sl=slice(i*50,i*50+50) if i<7 else slice(50,None)
                writer.writerow([side,k,scene,len(loss[sl]),int(right[sl].sum()),
                                 loss[sl].mean().item(),shape[sl].mean().item(),err[sl].mean().item()])
            print(k,int(right[:50].sum()),int(right[50:].sum()),loss[50:].mean().item(),flush=True)


if __name__=="__main__":
    policy()
    check(sys.argv[1],*map(Path,sys.argv[2:]))
