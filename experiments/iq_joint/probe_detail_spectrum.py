"""Source-only energy/direction interventions in unitary short-time Fourier coordinates."""
import csv
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

from bindings import VIEWS
from coherent_consensus import phase_tie
from export_long import held
from export_unified_g import native_model,policy
from iq_inverse import power
from probe_unified_g import source_reader


def swap(a,b,group):
    # Exactly exchange norms in non-overlapping orthogonal cells.
    def spec(v):
        return torch.fft.fft(v.cdouble().reshape(len(v),-1,256),norm="ortho").reshape(len(v),-1,group)
    def restore(v):
        return torch.fft.ifft(v.reshape(len(v),-1,256),norm="ortho").flatten(1).cfloat()
    left,right=spec(a),spec(b)
    def transport(source,ref):
        norm=source.norm(dim=-1,keepdim=True)
        out=torch.where(norm>1.e-12,source*(ref.norm(dim=-1,keepdim=True)/norm.clamp_min(1.e-12)),ref)
        torch.testing.assert_close(out.norm(dim=-1),ref.norm(dim=-1),rtol=1.e-6,atol=1.e-8)
        return restore(out)
    return transport(left,right),transport(right,left)


@torch.inference_mode()
def run(side,baseline,models,refs,readers,stats,out):
    y,trace=held(baseline,side)
    score=source_reader(side,readers,stats)
    with np.load(refs/(side+"-ref.npz"),allow_pickle=False) as d:
        if str(d["side"])!=side:
            raise ValueError("Mismatched source panel")
        x=torch.from_numpy(d["x"]).repeat(6,1)
        s=torch.from_numpy(d["s"])
    for col,w in ((11,s),(12,y-s)):
        torch.testing.assert_close(trace[...,col],power(w).reshape(len(y),-1,64).mean(2),rtol=2.e-5,atol=2.e-6)
    teacher=score(x)
    goal=teacher.argmax(1)
    def apply(key):
        m=native_model(side,key,models).cuda()
        return [torch.cat(p).cpu() for p in zip(*(m(q.cuda(),aux=True)[:2] for q in y.split(12)),strict=True)]
    direct,prior=apply("PD1")
    guided,other=apply("PD3")
    torch.testing.assert_close(prior,other)
    target=x if side=="wisig" else phase_tie(prior,x,torch.zeros(len(x),1))[0]
    ref=score(prior).argmax(1)==goal
    with out.open("x",encoding="utf8",newline="") as f:
        w=csv.writer(f)
        w.writerow(["side","model","mode","bins","scene","n","agree","fix","harm","kl","error"])
        def measure(key,mode,group,z):
            logits=score(z)
            hit=logits.argmax(1)==goal
            kl=F.kl_div(logits.log_softmax(1),teacher.softmax(1),reduction="none").sum(1)
            for j,scene in enumerate((*VIEWS[1:],"six")):
                u=slice(j*50,j*50+50) if j<6 else slice(None)
                w.writerow([side,key,mode,group,scene,len(hit[u]),int(hit[u].sum()),int((hit&~ref)[u].sum()),
                            int((~hit&ref)[u].sum()),float(kl[u].mean()),float(power(z[u]-target[u]).mean())])
            print(side,key,mode,group,int(hit.sum()),flush=True)
            f.flush()
        measure("PM0","full",0,prior)
        for key,z in (("PD1",direct),("PD3",guided),("reference",target)):
            measure(key,"full",0,z)
            for group in (1,16):
                radial,angular=swap(prior,z,group)
                measure(key,"energy_only",group,radial)
                measure(key,"direction_only",group,angular)


if __name__=="__main__":
    policy()
    run(sys.argv[1],*map(Path,sys.argv[2:]))
