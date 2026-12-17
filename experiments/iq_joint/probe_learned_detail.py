"""Compare learned source updates against the orthogonal clean reference, without TX truth."""
import csv
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from bindings import VIEWS
from coherent_consensus import phase_tie
from export_long import held
from export_unified_g import native_model,policy
from iq_inverse import power
from period_detail import ARMS
from probe_period_error import partition
from probe_unified_g import source_reader


@torch.inference_mode()
def probe(side,baseline,models,refs,readers,stats,out):
    score=source_reader(side,readers,stats)
    y,trace=held(baseline,side)
    with np.load(refs/(side+"-ref.npz"),allow_pickle=False) as d:
        if str(d["side"])!=side:
            raise ValueError("Incompatible held source")
        x=torch.from_numpy(d["x"]).repeat(6,1)
        s=torch.from_numpy(d["s"])
    for col,w in ((11,s),(12,y-s)):
        torch.testing.assert_close(trace[...,col],power(w).reshape(len(y),-1,64).mean(2),rtol=2.e-5,atol=2.e-6)
    teacher=score(x)
    goal=teacher.argmax(1)
    missing=24 if side=="wisig" else 0
    with out.open("x",encoding="utf8",newline="") as f:
        w=csv.writer(f)
        w.writerow(["side","key","scene","n","agree","fixed","damaged","kl","mse",
                    "local_error_removed","orthogonal_leakage","correction_cosine","fraction_better"])
        for i,key in enumerate(ARMS):
            model=native_model(side,key,models).cuda()
            chunks=[model(v.cuda(),aux=True)[:2] for v in y.split(12)]
            z,previous=[torch.cat(q).cpu() for q in zip(*chunks,strict=True)]
            del model,chunks
            if i==0:
                prior=previous
                target=x if side=="wisig" else phase_tie(prior,x,torch.zeros(len(x),1))[0]
                original=score(prior).argmax(1)==goal
                local=partition(prior,target-prior,missing)[1]
            else:
                torch.testing.assert_close(previous,prior)
            delta=z-prior
            shared,change,tail=partition(prior,delta,missing)
            leakage=power(shared+tail).mean(1)
            before=power(local).mean(1)
            after=power(local-change).mean(1)
            norm=power(delta).mean(1)
            if i and (leakage>1.e-10).any():
                raise ValueError("Nonlocal prediction in restricted variant")
            cos=(local*change.conj()).real.mean(1)/(before*power(change).mean(1)).clamp_min(1.e-18).sqrt()
            logits=score(z)
            hit=logits.argmax(1)==goal
            kl=F.kl_div(logits.log_softmax(1),teacher.softmax(1),reduction="none").sum(1)
            for j,scene in enumerate((*VIEWS[1:],"six")):
                u=slice(j*50,j*50+50) if j<6 else slice(None)
                w.writerow([side,key,scene,len(hit[u]),int(hit[u].sum()),int((hit&~original)[u].sum()),
                            int((~hit&original)[u].sum()),float(kl[u].mean()),float(power(z[u]-target[u]).mean()),
                            1.-float(after[u].sum()/before[u].sum()),float(leakage[u].sum()/norm[u].sum().clamp_min(1.e-10)),
                            float(cos[u].mean()),float((after[u]<before[u]).float().mean())])
            print("HELD_ONLY",side,key,int(hit.sum()),flush=True)
            f.flush()


if __name__=="__main__":
    policy()
    probe(sys.argv[1],*map(Path,sys.argv[2:]))
